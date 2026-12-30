# Model files

The detector loads its model from this folder.

| File | What it is |
| --- | --- |
| `model.json` | Class names, input size and rule settings. The training notebook writes a new one. |
| `hygienelens.onnx` | The exported model. See `MODEL_CARD.md`. |
| `hair.onnx` | Finds hair, so loose hair can be measured. MediaPipe selfie multiclass segmenter by Google, Apache 2.0, converted to ONNX. `"hair"` in `model.json` holds its limit. |
| `hygienelens-int8.onnx` | Optional INT8 model. Set `"wasmUrl"` in `model.json` to use it on the WASM (CPU) backend. |
| `metrics.json` | Optional. Test-set metrics that the landing page shows. The notebook writes it. |

If `hygienelens.onnx` is missing, the site still works: the detector says no model is deployed and lets
visitors load a `.onnx` file from their own computer instead.

Class names are matched loosely. `glove`, `Gloves` and `with_gloves` all count as `gloves`, and
`incorrect_mask` counts as `no_mask`. A Roboflow export works without renaming. If the ONNX file
was exported by Ultralytics, the class names stored inside it are used, and they take priority over
`classes` here.
