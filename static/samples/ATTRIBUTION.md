# Sample gallery sources

The 50 images in this folder are resized copies (at most 720 px on the long side, JPEG quality 82,
metadata stripped) of AI-generated images from the benchmark datasets. Each one is a Mode 1 true
positive for GPT-6 Luna: the dataset labels it generated, and GPT-6 Luna's default verdict was
generated. `samples.json` records the dataset id, stratum, generator and GPT-6 Luna score of each.

| dataset | source | images | license |
|---|---|---:|---|
| Defactify | HF `Rajarshi-Roy-research/Defactify_Image_Dataset` | 20 | not stated on the dataset card |
| Community Forensics | HF `OwensLab/CommunityForensics-Eval` | 13 | CC BY-NC-SA 4.0 |
| Tiny-GenImage | HF `TheKernel01/Tiny-GenImage` | 11 | CC BY-NC-SA 4.0 |
| AI art (OmAlve) | HF `OmAlve/Real-VS-AI-Art` | 6 | not stated on the dataset card |

The images remain under the terms of their source datasets.
