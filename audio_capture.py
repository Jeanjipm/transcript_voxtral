"""
Capture micro pour Voxtral Dictée.

On enregistre en mono 16 kHz (format attendu par Voxtral et Whisper),
on tamponne en RAM dans une liste de chunks numpy, puis on écrit un WAV
temporaire à `stop()`. Pas de conversion ni resampling : sounddevice gère.

Pourquoi 16 kHz ? C'est la fréquence d'échantillonnage native des modèles
de speech-to-text grand public (économie de calcul vs 44.1 kHz, qualité
vocale identique).

## Contrat de threads (important)

Cette classe est conçue pour être pilotée par UN SEUL thread
(`dictation-worker`, cf. dictation_controller.py) : `start`, `stop`,
`prewarm` et `shutdown` ne doivent jamais être appelés en parallèle.
C'est ce qui permet de garder le verrou interne réduit au strict minimum.

Le verrou `_state_lock` ne protège QUE le drapeau `_recording`, et n'est
jamais tenu pendant un appel PortAudio. Raison : construire un
`sd.InputStream` coûte ~4,1 s sur cette machine (mesuré). L'ancienne
version tenait le verrou pendant cette construction, si bien qu'un appui
sur le raccourci se bloquait dessus — et comme le callback clavier de macOS
a un budget d'environ 1 seconde, macOS désactivait la surveillance clavier
et le relâchement de touche n'arrivait jamais.

`_on_audio` tourne dans le thread temps-réel CoreAudio et ne prend AUCUN
verrou : y bloquer provoquerait des pertes d'échantillons, et prendre un
verrou que d'autres threads peuvent tenir longtemps est une inversion de
priorité.

## L'arrêt du flux passe par le fil audio (important)

On n'appelle JAMAIS `stream.stop()`, `abort()` ni `close()` sur un flux qui
tourne. Mesuré sur macOS 27.0.1 avec sounddevice 0.5.5 : ces trois appels
se figent pour toujours, de façon aléatoire (entre le 3ᵉ et le 57ᵉ cycle
sur un banc qui ne fait qu'ouvrir et arrêter le micro). C'est un
interblocage entre PortAudio et CoreAudio : notre fil attend, dans
`AudioOutputUnitStop`, un verrou que tient le fil audio, lequel attend, dans
le `startStopCallback` de PortAudio, un verrou que tient notre fil. Vu de
l'app : l'icône restait rouge après le relâchement, rien n'était transcrit,
et il fallait quitter.

La parade (`_halt_stream`) : on lève un drapeau, et c'est le callback audio
qui arrête le flux en levant `sd.CallbackStop`. Le fil audio s'arrête alors
lui-même, sans croiser personne. Une fois le flux inactif, `stream.stop()`
ne fait plus que ranger l'état de PortAudio et ne peut plus se coincer.
800 cycles sans un seul gel sur le même banc.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf


SAMPLE_RATE = 16_000
CHANNELS = 1
DTYPE = "int16"  # économise la RAM vs float32, qualité identique pour la voix

# Nombre de reconstructions du stream après un échec de démarrage. Une seule :
# un second échec signifie que le micro est réellement indisponible
# (permission refusée, aucun périphérique d'entrée) et doit remonter en
# erreur visible, pas boucler.
DEFAULT_START_RETRIES = 1

# Temps laissé au fil audio pour arrêter le flux de lui-même. Un callback
# arrive toutes les quelques dizaines de millisecondes : deux secondes sans
# en voir un seul, c'est que le périphérique ne répond plus.
HALT_TIMEOUT_S = 2.0


class AudioRecorder:
    """
    Enregistreur audio non-bloquant.

    Usage :
        rec = AudioRecorder()
        rec.start()
        ...  # parler
        wav_path = rec.stop()  # Path vers un WAV temporaire
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        dtype: str = DTYPE,
        start_retries: int = DEFAULT_START_RETRIES,
        silence_padding_ms: int = 0,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        self.start_retries = start_retries
        self.silence_padding_ms = silence_padding_ms
        self._stream: sd.InputStream | None = None
        self._chunks: list[np.ndarray] = []
        self._state_lock = threading.Lock()
        self._recording = False
        # Signalements du pilote audio (échantillons perdus…) pendant la
        # dictée en cours. Écrits par le thread temps-réel, lus par `stop()`.
        self._status_events = 0
        self._last_status: Any = None
        # Demande d'arrêt adressée au fil audio, et son accusé de réception
        # (cf. `_halt_stream` et la docstring du module).
        self._halt = False
        self._halted = threading.Event()

    # ---- API publique ----

    def start(self) -> None:
        """Démarre la capture. Idempotent : un appel start() pendant un
        enregistrement déjà en cours est ignoré.

        Le `sd.InputStream` est créé lazy au premier appel et conservé
        entre les dictées : sa fermeture libère le device CoreAudio qui
        rendort alors le hardware micro, et le réveil au prochain start
        coûte ~4 s sur Apple Silicon (mesuré). En gardant le stream
        ouvert, on évite ce coût à chaque dictée.

        En cas d'échec, `_recording` est remis à False. C'est le correctif
        d'un bug où le drapeau restait bloqué à True après un
        `PortAudioError` : l'app affichait alors l'icône « enregistrement »
        et n'enregistrait plus jamais rien, jusqu'au redémarrage.
        """
        with self._state_lock:
            if self._recording:
                return
            # Réassignation, PAS .clear() : un callback temps-réel retardataire
            # peut encore détenir une référence à l'ancienne liste. Il y
            # écrira sans polluer l'enregistrement qui commence.
            self._chunks = []
            self._status_events = 0
            self._last_status = None
            self._recording = True

        try:
            self._start_stream_with_retry()
        except Exception:
            with self._state_lock:
                self._recording = False
            raise

    def stop(self) -> Path:
        """
        Arrête la capture, écrit un WAV temporaire et retourne son chemin.
        Lève RuntimeError si aucun enregistrement n'est en cours.

        On stop() le stream sans le close() : le device reste alloué côté
        PortAudio/CoreAudio pour éviter le coût de re-init au prochain start.
        Le close() final est délégué à shutdown().
        """
        with self._state_lock:
            if not self._recording:
                raise RuntimeError("stop() appelé sans start() préalable")
            # Baisser le drapeau AVANT stream.stop() : c'est ce qui garantit
            # qu'aucun callback ne peut plus ajouter d'échantillons une fois
            # Pa_StopStream revenu (cf. _on_audio).
            self._recording = False

        if self._stream is not None:
            # Après ce point, plus aucun sample n'arrive : le fil audio a
            # fini son dernier callback avant de s'arrêter.
            try:
                self._halt_stream(self._stream)
            except sd.PortAudioError:
                # Périphérique disparu en cours d'enregistrement (casque
                # débranché) : on garde ce qui a été capté avant la coupure.
                self._discard_stream()

        chunks = self._chunks
        self._chunks = []

        if self._status_events:
            # Trace de diagnostic : le pilote a signalé un incident (le plus
            # souvent des échantillons perdus). Sans elle, une dictée trouée
            # ne laissait aucun indice sur ce qui s'était passé côté micro.
            print(
                f"[audio_capture] {self._status_events} signalement(s) du "
                f"pilote audio pendant la dictée (dernier : "
                f"{self._last_status}).",
                file=sys.stderr,
            )

        if not chunks:
            # Cas où l'utilisateur a relâché immédiatement : on écrit
            # quand même un WAV vide pour ne pas casser le pipeline aval.
            audio = np.zeros((0, self.channels), dtype=self.dtype)
        else:
            audio = np.concatenate(chunks, axis=0)

        return self._write_wav(audio)

    def shutdown(self) -> None:
        """Ferme proprement le stream — à appeler au quit de l'app.

        Pendant la durée de vie de l'app on garde le stream ouvert (cf. start()).
        Au shutdown on libère le device pour ne pas laisser de fuite
        côté CoreAudio.
        """
        with self._state_lock:
            self._recording = False
        self._discard_stream()

    def reset_device(self) -> None:
        """Le micro par défaut a changé : jeter le stream et faire relire la
        liste des périphériques à PortAudio.

        Sans la réinitialisation, `prewarm()` rebâtirait un stream sur le
        périphérique d'AVANT : PortAudio fige la liste des périphériques (et
        donc l'index du « par défaut ») à son initialisation. C'est pour ça
        que `shutdown()` + `prewarm()` ne suffisaient pas.

        Ignoré pendant un enregistrement : le contrôleur diffère l'appel à
        la fin de la dictée, et `stop()` sait de toute façon survivre à la
        disparition du périphérique.
        """
        with self._state_lock:
            if self._recording:
                return
        self._discard_stream()
        self._reinit_portaudio()

    def prewarm(self) -> None:
        """Pré-initialise le stream micro pour amortir le coût d'init CoreAudio.

        Crée + start + stop le stream sans toucher au drapeau `_recording`,
        donc sans interférer avec une dictée. Les samples captés pendant le
        bref start/stop sont ignorés par `_on_audio` (`_recording` est False).

        La construction du stream (~4,1 s) se fait HORS de tout verrou : c'est
        le point qui bloquait le callback clavier dans l'ancienne version.
        """
        with self._state_lock:
            # Si _recording est True, l'utilisateur a déjà déclenché une
            # dictée — le stream est chaud par le start réel, rien à faire.
            if self._recording:
                return

        self._ensure_stream()  # ~4,1 s, hors verrou
        try:
            assert self._stream is not None
            self._begin_stream(self._stream)
            self._halt_stream(self._stream)
        except (sd.PortAudioError, OSError):
            # Stream dans un état imprévu : on le jette pour que le prochain
            # start() en reconstruise un propre plutôt que d'en hériter.
            self._discard_stream()

    @property
    def is_recording(self) -> bool:
        with self._state_lock:
            return self._recording

    # ---- Gestion du stream ----

    def _ensure_stream(self) -> None:
        """Construit le stream s'il n'existe pas. ~4,1 s. Jamais sous verrou."""
        if self._stream is not None:
            return
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
            callback=self._on_audio,
            finished_callback=self._halted.set,
        )

    def _begin_stream(self, stream: sd.InputStream) -> None:
        """Démarre le flux, toute demande d'arrêt précédente effacée."""
        self._halt = False
        self._halted.clear()
        stream.start()

    def _halt_stream(self, stream: sd.InputStream) -> None:
        """Arrête un flux qui tourne SANS risquer l'interblocage PortAudio.

        Le fil audio s'arrête lui-même au callback suivant (cf. `_on_audio`
        et la docstring du module) ; on attend qu'il l'ait fait, puis
        `stream.stop()` range l'état de PortAudio pour permettre un nouveau
        `start()`. Sur un flux déjà inactif, on ne fait que ce rangement.

        Si le fil audio ne répond pas dans `HALT_TIMEOUT_S`, c'est qu'il ne
        tourne plus (périphérique débranché) : on retombe sur l'arrêt
        direct, qui dans ce cas ne croise plus personne.
        """
        if stream.active:
            self._halted.clear()
            self._halt = True
            try:
                if not self._halted.wait(HALT_TIMEOUT_S):
                    print(
                        f"[audio_capture] le fil audio n'a pas arrêté le flux "
                        f"en {HALT_TIMEOUT_S:.0f} s (périphérique muet ?) — "
                        f"arrêt direct.",
                        file=sys.stderr,
                    )
            finally:
                self._halt = False
        stream.stop()

    def _discard_stream(self) -> None:
        """Arrête et ferme le stream courant, sans jamais lever."""
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            # Jamais de close() sur un flux qui tourne : même interblocage
            # que stop() (cf. la docstring du module).
            self._halt_stream(stream)
        except Exception:  # noqa: BLE001 — on ferme quoi qu'il arrive
            pass
        try:
            stream.close()
        except Exception:  # noqa: BLE001
            pass

    def _start_stream_with_retry(self) -> None:
        """Démarre le stream, en le reconstruisant une fois si nécessaire.

        Pourquoi une reprise : PortAudio met en cache la liste des
        périphériques à son initialisation. Un casque branché (ou débranché,
        ou un Mac sortant de veille) après le lancement de l'app rend le
        stream existant invalide et l'index du périphérique « par défaut »
        périmé — `start()` lève alors `PortAudioError`. On force donc une
        réinitialisation de PortAudio avant de reconstruire, sinon on
        rebâtirait un stream sur la même liste périmée.
        """
        last_error: Exception | None = None
        for attempt in range(self.start_retries + 1):
            try:
                self._ensure_stream()
                assert self._stream is not None
                self._begin_stream(self._stream)
                return
            except (sd.PortAudioError, OSError) as exc:
                last_error = exc
                self._discard_stream()
                if attempt == self.start_retries:
                    break
                print(
                    f"[audio_capture] démarrage micro échoué ({exc}) — "
                    f"réinitialisation de PortAudio et nouvelle tentative.",
                    file=sys.stderr,
                )
                self._reinit_portaudio()

        assert last_error is not None
        raise last_error

    @staticmethod
    def _reinit_portaudio() -> None:
        """Purge le cache de périphériques de PortAudio. Best-effort.

        `_terminate`/`_initialize` sont des API privées de sounddevice, mais
        c'est le seul moyen de faire relire la liste des périphériques sans
        redémarrer le process. Si elles disparaissent d'une version future,
        on continue sans : la reprise se contentera de reconstruire le stream.
        """
        try:
            sd._terminate()
            sd._initialize()
        except Exception:  # noqa: BLE001
            pass

    def _pad(self, audio: np.ndarray) -> np.ndarray:
        """Ajoute du silence de chaque côté de l'enregistrement.

        Les modèles de reconnaissance vocale sont entraînés sur des fenêtres
        rembourrées de silence et se comportent mal quand la parole commence
        ou finit exactement au bord du fichier — le premier ou le dernier mot
        y perd des phonèmes. Quelques centaines de millisecondes de zéros
        coûtent 8 Ko et suppriment cette classe d'erreur.
        """
        if self.silence_padding_ms <= 0 or audio.shape[0] == 0:
            return audio
        pad_frames = int(self.sample_rate * self.silence_padding_ms / 1000)
        silence = np.zeros((pad_frames, self.channels), dtype=self.dtype)
        return np.concatenate([silence, audio, silence], axis=0)

    def _write_wav(self, audio: np.ndarray) -> Path:
        """Écrit `audio` dans un WAV temporaire et retourne son chemin."""
        audio = self._pad(audio)
        # mkstemp renvoie (fd, path) : on ferme le fd immédiatement pour
        # éviter une fuite de descripteur à chaque dictée (soundfile
        # rouvre le fichier en écriture indépendamment).
        fd, path_str = tempfile.mkstemp(suffix=".wav", prefix="voxtral_")
        os.close(fd)
        wav_path = Path(path_str)
        sf.write(wav_path, audio, self.sample_rate, subtype="PCM_16")
        return wav_path

    # ---- Callback sounddevice ----

    def _on_audio(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """Thread temps-réel CoreAudio. AUCUN verrou, aucun syscall.

        La lecture non synchronisée de `_recording` est correcte : `stop()`
        met le drapeau à False *puis* appelle `Pa_StopStream`, qui attend la
        fin du callback en vol. Un callback qui aurait passé le test juste
        avant termine donc son `append` avant que `stop()` ne revienne, et
        ses échantillons sont bien inclus. Et comme `start()` réassigne
        `_chunks` à une liste neuve, un callback vraiment retardataire écrit
        dans l'ancienne liste, sans polluer la dictée suivante.

        `status` signale les incidents du pilote (overflow = échantillons
        perdus). On se contente de les compter et de garder le dernier : ni
        verrou ni écriture ici, c'est `stop()` qui les journalise.

        `_halt` : c'est ICI que le flux s'arrête (cf. `_halt_stream`).
        `stop()` baisse `_recording` avant de lever `_halt`, donc aucun
        échantillon de la dictée n'est perdu par cette sortie.
        """
        if self._halt:
            raise sd.CallbackStop
        if not self._recording:
            return
        if status:
            self._status_events += 1
            self._last_status = status
        self._chunks.append(indata.copy())
