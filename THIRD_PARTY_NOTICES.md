# Third-party code, models and data

The repository contains only the code, the example recordings of the online service (`deploy/demo/`, synthetic recordings made from public speech) and subset fonts. Model weights and other data are not included; they are downloaded from the original sources on first run (`tools/fetch_data.py`) or produced by training.

## Code

| File | Origin | License | Changes |
|---|---|---|---|
| `vm/tse.py` | ESPnet `espnet2/enh/` TD-SpeakerBeam files (Copyright 2023 Wangyou Zhang) | Apache-2.0 | Only the configuration this app uses is kept (non-causal, gLN, multiplicative adaptation layer). Layer names match the original, so the original weights load unchanged |
| The TCN part of `vm/tse.py` | kaituoxu/Conv-TasNet | MIT | Carried over through ESPnet |
| `vm/samresnet.py` | WeSpeaker `wespeaker/models/` SimAM-ResNet | Apache-2.0 | Only the model definition was ported (importing the whole package pulls in modules that do not match the current torchaudio) |

## Libraries and models used at run time

| Name | Used for | License |
|---|---|---|
| Silero VAD | Finding speech segments | MIT |
| SpeechBrain, `speechbrain/spkrec-ecapa-voxceleb` | ECAPA speaker fingerprint (base of the commercial option) | Apache-2.0 (the terms of the VoxCeleb training data need to be checked separately) |
| `gaunernst/wespeaker-voxblink2-samresnet34-ft` | Base of the default speaker fingerprint | No license stated; its training data VoxBlink2 is CC BY-NC-SA 4.0, so it is treated as non-commercial |
| ESPnet `Wangyou_Zhang_librimix_train_enh_tse_td_speakerbeam_raw` | Starting point of target speaker extraction | CC BY 4.0 |
| faster-whisper, Whisper | Transcription (optional) | MIT |
| Streamlit | Interface | Apache-2.0 |
| FastAPI, Uvicorn, python-multipart | Online service server | MIT, BSD-3-Clause, Apache-2.0 |
| Gowun Batang, Pretendard | Streamlit interface fonts (CDN) | SIL OFL 1.1 |
| Gowun Batang, Pretendard | Online service fonts. Subset to 2,350 common Hangul characters and placed in `web/static/fonts/`; the font names were changed to VM Serif and VM Sans under the OFL reserved-name clause. The original license files are kept alongside | SIL OFL 1.1 |

## Weights trained here (not in the repository)

| Weights | Base | Training data | Permitted use |
|---|---|---|---|
| `models/alt/voxblink2_samresnet34_ko` | VoxBlink2 SimAM-ResNet34 | Zeroth-Korean, RIRS_NOISES (simulated reverberation, 843 point noises) | Non-commercial, following the base model's terms |
| `models/alt/ecapa_ko` | SpeechBrain ECAPA | Zeroth-Korean, RIRS_NOISES (simulated reverberation, 843 point noises) | Base and data allow commercial use (attribution) |
| `models/tse/td_speakerbeam_ko.pth` | ESPnet TD-SpeakerBeam | Zeroth-Korean, RIRS_NOISES (simulated reverberation, 843 point noises) | CC BY 4.0 derivative; attribution |

## Data

| Data | Used for | License |
|---|---|---|
| Zeroth-Korean (OpenSLR 40) | Training set for fine-tuning; test set for building the test sets and for evaluation | CC BY 4.0 |
| OpenSLR 28 RIRS_NOISES | Simulated reverberation and point noises for training; measured reverberation for testing | Apache-2.0 |
| DEMAND (Zenodo 1227121) | Testing only | CC BY 4.0 |
| Pansori-TEDxKR (OpenSLR 58) | Testing only; not modified or redistributed | CC BY-NC-ND 4.0 |
| AMI Meeting Corpus, three groups of the test split (ES2004, IS1009, TS3003); ground truth from the RTTM files of pyannote AMI-diarization-setup | Validation on real recordings only | CC BY 4.0 (RTTM: MIT) |
| MSDWild (X-LANCE, Shanghai Jiao Tong University), Korean videos only | Validation on real Korean recordings only; not in the repository, only totals are reported | Research consent form (no commercial use or redistribution; citation required) |
| LibriSpeech samples, VOiCES samples | Other people's voices in the demo and hard sets; English speakers in the online service's example recordings | CC BY 4.0 |
| Five Zeroth-Korean test-set speakers | The target and family roles in the online service's example recordings (`deploy/demo/`, `tools/make_public_demo.py`), mixed with added noise and phone quality | CC BY 4.0 |
| Target voice | Demo and hard sets | The creator's own recording; not in the repository |
