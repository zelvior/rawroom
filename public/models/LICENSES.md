# Third-party model notices

RawRoom's optional ONNX assets retain their upstream copyright and license
notices. These notices apply to the weights, not to RawRoom's own source code.

## Photo model collection

The 2x/4x photo upscalers, IS-Net segmentation graph, and GFPGAN restoration
graph are format conversions distributed by
[hz01/photo-ai-models](https://github.com/hz01/photo-ai-models). Its complete
attribution and change notes are in [licenses/photo-ai-models-LICENSES.md](licenses/photo-ai-models-LICENSES.md).

- Real-ESRGAN x4plus anime 6B: BSD 3-Clause, Xintao Wang and contributors.
- RealPLKSR 2x/4x photo graphs: CC BY 4.0, Philip Hofmann (Phhofm).
  Legal code: https://creativecommons.org/licenses/by/4.0/legalcode
- IS-Net general use: Apache 2.0; ONNX export by rembg/Daniel Gatis, MIT.
- GFPGAN v1.4: Apache 2.0, Tencent ARC; see the upstream third-party notices.

## LaMa

The exact LaMa INT8 file is the file identified by the
[ThePaulin/ImageQA model notice](https://github.com/ThePaulin/ImageQA/blob/main/public/models/NOTICE.txt)
with SHA-256 `cab19978adc306622fe37ef60d4a52103b99c98141d499c2a2366a7ed1255dbe`.
LaMa is by Roman Suvorov et al. and is Apache-2.0 licensed. The ONNX conversion
and weight-only INT8 quantization are attributed there to g-ronimo. The license
and notice are retained in [licenses/apache-2.0.txt](licenses/apache-2.0.txt)
and [licenses/lama-NOTICE.txt](licenses/lama-NOTICE.txt).

## YuNet

YuNet small is from
[ShiqiYu/libfacedetection.train](https://github.com/ShiqiYu/libfacedetection.train),
copyright Shiqi Yu, under the BSD 3-Clause license. The upstream license is
retained in [licenses/yunet-BSD-3-Clause.txt](licenses/yunet-BSD-3-Clause.txt).

No endorsement by any upstream author or repository is implied.
