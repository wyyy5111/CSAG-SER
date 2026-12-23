# Data and model setup

| Resource | Download |
| --- | --- |
| Berlin Database of Emotional Speech, 535 WAV files | [Zenodo record](https://zenodo.org/records/7447302) · [Download ZIP](https://zenodo.org/records/7447302/files/emodb.zip?download=1) |
| CASIA, 1,200 WAV files | [Hugging Face, fixed revision](https://huggingface.co/datasets/BillyLin/CASIA_speech_emotion_recognition/tree/5469c2f7b5fbf09cd9fbef550aa685d61c05c306/CASIA) · [AI Studio](https://aistudio.baidu.com/datasetdetail/209512) |
| Whisper large-v3 | [OpenAI](https://huggingface.co/openai/whisper-large-v3) |
| XLS-R 2B | [Meta](https://huggingface.co/facebook/wav2vec2-xls-r-2b) |

Use each provider's access conditions. Keep all downloaded files outside version control. The following optional commands use the Hugging Face CLI.

```bash
hf download BillyLin/CASIA_speech_emotion_recognition --repo-type dataset --revision 5469c2f7b5fbf09cd9fbef550aa685d61c05c306 --include 'CASIA/*' --local-dir data/casia
hf download openai/whisper-large-v3 --include config.json preprocessor_config.json model.safetensors --local-dir models/whisper
hf download facebook/wav2vec2-xls-r-2b --include config.json preprocessor_config.json pytorch_model.bin --local-dir models/xlsr
```

Extract the EMO-DB ZIP under `data/emodb/`. The importer searches subdirectories recursively. It matches files by SHA-256, so the original directory layout and filenames can vary. Four WAV containers in the Zenodo archive have alternative file hashes. Their decoded samples must match the recorded hashes in [emodb_containers.json](data_splits/emodb_containers.json).

[protocol.csv](data_splits/protocol.csv) records the input order, class, speaker code and split for each recording. The EMO-DB columns agree. For CASIA, `split_random` defines the main experiment and `split` defines the speaker-disjoint acoustic controls. The CASIA numbers in utterance IDs are local indices. Match files by digest before using these IDs.

The [model manifest](configs/model_files.json) pins the configuration, preprocessor and weight files by digest. Only use trusted model files.
