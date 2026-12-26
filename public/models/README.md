# RawRoom on-demand ONNX assets

The application does not commit large weight files. Model Manager downloads these
assets only when requested, verifies the SHA-256 digest, and stores them in
IndexedDB. You can also choose a compatible local ONNX file with **Import ONNX**.
No image pixels are sent to these asset hosts.

| ID | Asset | Bytes | SHA-256 | Input / output contract |
| --- | --- | ---: | --- | --- |
| `realesrgan-x4` | [Real-ESRGAN anime x4](https://raw.githubusercontent.com/hz01/photo-ai-models/main/v1/anime_x4.onnx) | 9,054,130 | `7acf424567d0bccbf1266ed34dad597b429eb7f03ea0df8fc44f0ae64c343975` | RGB `[1,3,128,128]` → RGB `[1,3,512,512]`, 0–1 |
| `realesrgan-x2` | [Photo detail 2x](https://raw.githubusercontent.com/hz01/photo-ai-models/main/v3/photo_x2.onnx) | 14,988,054 | `54ff1ca7424e7e266dfa80c9546200cf3caa931c9b58944d004f5164270af6db` | RGB `[1,3,256,256]` → RGB `[1,3,512,512]`, 0–1 |
| `u2net` | [IS-Net segmentation](https://raw.githubusercontent.com/hz01/photo-ai-models/main/v3/cutout.onnx) | 51,579,745 | `67daaea1e6762a1cfc227a4a1d56e8ed62e29f62620454c2663e47b71f3e3984` | RGB `[1,3,1024,1024]` → mask `[1,1,1024,1024]`, 0–1 |
| `lama` | [LaMa INT8](https://raw.githubusercontent.com/UknowNull/biliClipFlow/main/src-tauri/resources/inpaint/lama_512_int8.onnx) | 62,074,990 | `cab19978adc306622fe37ef60d4a52103b99c98141d499c2a2366a7ed1255dbe` | RGBA `[1,4,512,512]` → RGB `[1,3,512,512]`, 0–1; RGB and mask are concatenated |
| `face-detector` | [YuNet small](https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/master/onnx/yunet_s_320_320.onnx) | 232,557 | `beb05bf2378aee45cd7c41056da07265b7bb91041ed1b06f923819a9c744ec36` | RGB `[1,3,320,320]`, 0–255 → YuNet cls/obj/bbox/kps tensors |
| `face-restorer` | [GFPGAN v1.4](https://raw.githubusercontent.com/hz01/photo-ai-models/main/v1/face_restore.onnx) | 85,467,139 | `4c5bd82998f879c9d662be7929a0e9baadfcbd3723d724b5ff8e3ca993d81ea5` | RGB `[1,3,512,512]` → RGB `[1,3,512,512]`, 0–1 |

The IDs are stable compatibility keys. In particular, `realesrgan-x2` currently
names the RealPLKSR photo graph and `u2net` names the IS-Net graph; the UI shows
the actual architecture rather than claiming a different model.

## Runtime notes

- Fixed-shape upscalers are resized at the model boundary and tiled at their
  native input size. Other operations resize crops/ROIs as documented in the
  worker adapters.
- YuNet expects raw 0–255 RGB. Its class and objectness outputs already contain
  sigmoid probabilities; RawRoom decodes the three feature levels and applies
  non-maximum suppression.
- LaMa's single input contains RGB followed by the mask. Its output is 0–1.
- If a model is unavailable or incompatible, the existing Lanczos, diffusion,
  or conservative local-DSP fallback is used where one exists. Background
  removal still requires a cached segmentation model.

## Attribution and licenses

See [LICENSES.md](LICENSES.md) and the files in [licenses/](licenses/). The
photo-model collection's attribution is reproduced from
[hz01/photo-ai-models](https://github.com/hz01/photo-ai-models/blob/main/LICENSES.md).
LaMa attribution and the Apache license are retained from
[ThePaulin/ImageQA](https://github.com/ThePaulin/ImageQA/blob/main/public/models/NOTICE.txt).
YuNet is BSD-3-Clause; see its upstream license.
