"""
Visual, human-facing audio forensic dashboard with biometrics.

This module creates a multi-panel matplotlib dashboard for an audio file:
- Waveform (for breathing/pauses)
- Spectrogram with typical AI / codec cutoffs highlighted
- Pitch contour (prosody / robotic intonation)
- Biometric match score against a reference speaker (SpeechBrain ECAPA)

Usage (from a notebook):

    from audio_auth.visual_forensics import VisualAudioForensics

    viz = VisualAudioForensics()
    viz.generate_dashboard("fake-aish.mp3", reference_path="real-aish.mp3")

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from speechbrain.inference.speaker import SpeakerRecognition


@dataclass
class BiometricResult:
    """Structured biometric comparison output."""
    similarity: float
    status_text: str
    color: str


class VisualAudioForensics:
    """
    Generate visual forensic dashboards for audio, including:
    - Waveform
    - Spectrogram (with common cut-off lines)
    - Pitch contour (F0)
    - Biometric match score (if a reference audio is provided)
    """

    def __init__(
        self,
        model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
        savedir: str = "tmp_model",
        enable_biometrics: bool = True,
    ) -> None:
        """
        Initialize the visual forensics tool.

        Args:
            model_source: Hugging Face identifier for the speaker model.
            savedir: Directory where SpeechBrain will download/store the model.
            enable_biometrics: Whether to attempt loading the biometric model.
        """
        self.verification_model: Optional[SpeakerRecognition] = None
        self.biometrics_enabled: bool = False

        if enable_biometrics:
            print("Loading biometric model...")
            try:
                self.verification_model = SpeakerRecognition.from_hparams(
                    source=model_source,
                    savedir=savedir,
                )
                self.biometrics_enabled = True
                print("Biometric model loaded.")
            except Exception as exc:
                print(f"Warning: could not load biometric model: {exc}")
                self.biometrics_enabled = False

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def generate_dashboard(
        self,
        suspect_path: str | Path,
        reference_path: str | Path | None = None,
        output_path: str | Path | None = None,
        show: bool = True,
    ) -> Path:
        """
        Generate a forensic dashboard PNG for the suspect audio.

        Args:
            suspect_path: Path to suspicious audio.
            reference_path: Optional path to a reference audio (for biometrics).
            output_path: Optional path to save PNG; defaults to:
                "Forensic_Report_<basename>.png" alongside the script.
            show: If True, call plt.show() at the end (for notebooks).

        Returns:
            Path to the saved PNG file.
        """
        suspect_path = Path(suspect_path)
        if output_path is None:
            output_path = Path(f"Forensic_Report_{suspect_path.stem}.png")
        else:
            output_path = Path(output_path)

        print(f"Generating forensic dashboard for: {suspect_path}...")

        # 1. Load audio (keep native sample rate)
        y, sr = librosa.load(str(suspect_path), sr=None)

        # 2. Setup figure / layout
        fig = plt.figure(figsize=(14, 10))
        gs = fig.add_gridspec(3, 2)
        fig.suptitle(
            f"Audio Forensic Report: {suspect_path.name}",
            fontsize=16,
            fontweight="bold",
        )

        # --- A. Waveform ----------------------------------------------------
        ax_wave = fig.add_subplot(gs[0, :])
        librosa.display.waveshow(y, sr=sr, axis="time", ax=ax_wave, color="blue", alpha=0.6)
        ax_wave.set_title("Temporal Analysis (Look for natural breathing gaps)")
        ax_wave.set_xlabel("Time (s)")

        # --- B. Spectrogram --------------------------------------------------
        ax_spec = fig.add_subplot(gs[1, :])
        S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        img = librosa.display.specshow(
            S,
            y_axis="linear",
            x_axis="time",
            sr=sr,
            ax=ax_spec,
            cmap="inferno",
        )
        ax_spec.set_title("Spectral Analysis (Look for hard cutoffs at 11kHz / 16kHz)")
        fig.colorbar(img, ax=ax_spec, format="%+2.0f dB")

        # Annotate common cutoff lines
        ax_spec.axhline(
            y=11025,
            color="cyan",
            linestyle="--",
            alpha=0.8,
            label="11 kHz (older TTS / AI artifacts)",
        )
        ax_spec.axhline(
            y=16000,
            color="lime",
            linestyle="--",
            alpha=0.8,
            label="16 kHz (MP3 / standard)",
        )
        ax_spec.legend(loc="upper right")

        # --- C. Pitch contour ----------------------------------------------
        ax_pitch = fig.add_subplot(gs[2, 0])
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
        )
        times = librosa.times_like(f0, sr=sr)
        ax_pitch.plot(times, f0, label="Pitch (F0)", color="red", linewidth=2)
        ax_pitch.set_title("Prosody Check (long flat stretches may sound robotic)")
        ax_pitch.set_ylabel("Frequency (Hz)")
        ax_pitch.set_xlabel("Time (s)")
        ax_pitch.legend()

        # --- D. Biometric match score --------------------------------------
        ax_bio = fig.add_subplot(gs[2, 1])
        bio_result = self._compute_biometric_result(suspect_path, reference_path)

        ax_bio.bar(["Match Confidence"], [bio_result.similarity], color=bio_result.color, alpha=0.7)
        ax_bio.set_ylim(0.0, 1.0)
        ax_bio.axhline(
            y=0.80,
            color="green",
            linestyle=":",
            label="Verification Threshold",
        )
        ax_bio.set_title(f"Biometric Result: {bio_result.status_text}")
        ax_bio.text(
            0,
            bio_result.similarity / 2 if bio_result.similarity > 0 else 0.02,
            f"{bio_result.similarity * 100:.1f}%",
            ha="center",
            color="white",
            fontweight="bold",
            fontsize=14,
        )
        ax_bio.legend(loc="upper right")

        # Layout and save
        plt.tight_layout()
        fig.savefig(output_path, dpi=150)
        print(f"Forensic report saved as: {output_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

        return output_path

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _compute_biometric_result(
        self,
        suspect_path: Path,
        reference_path: str | Path | None,
    ) -> BiometricResult:
        """
        Compute biometric similarity between suspect and reference.

        Returns:
            BiometricResult with similarity in [0,1], label and color.
        """
        if not self.biometrics_enabled:
            return BiometricResult(
                similarity=0.0,
                status_text="Biometrics disabled or model unavailable",
                color="gray",
            )

        if not reference_path:
            return BiometricResult(
                similarity=0.0,
                status_text="No reference audio provided",
                color="gray",
            )

        reference_path = Path(reference_path)
        if not reference_path.exists():
            return BiometricResult(
                similarity=0.0,
                status_text="Reference audio not found",
                color="gray",
            )

        try:
            score, prediction = self.verification_model.verify_files(
                str(suspect_path),
                str(reference_path),
            )
            similarity = float(score)

            if similarity > 0.80:
                status = "MATCH (High Confidence)"
                color = "green"
            elif similarity > 0.60:
                status = "UNCERTAIN (Possible Match)"
                color = "orange"
            else:
                status = "MISMATCH (Imposter)"
                color = "red"

            return BiometricResult(similarity=similarity, status_text=status, color=color)

        except Exception as exc:
            print(f"Biometric comparison failed: {exc}")
            return BiometricResult(
                similarity=0.0,
                status_text="Biometric comparison failed",
                color="gray",
            )


if __name__ == "__main__":
    # Example usage
    viz = VisualAudioForensics()

    # Uncomment & adjust these if you want to run from CLI:
    # viz.generate_dashboard("fake-aish.mp3", "real-aish.mp3")
    # viz.generate_dashboard("real-aish-2.mp3", "real-aish.mp3")
    # viz.generate_dashboard("deepfake-obama.mp3", "obama-original.wav")
    pass
