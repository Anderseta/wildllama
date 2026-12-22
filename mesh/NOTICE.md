# FLiTo on Wildllama

Research use only. Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.
Read [LICENSE_MODEL](LICENSE_MODEL). The weights are for non-commercial scientific research and academic development only. The license excludes product development and commercial use.

This is an independent research adapter for [apple/FLiTo](https://huggingface.co/apple/FLiTo), 4-step DMD-init, based on the [published architecture](https://github.com/apple-aiml-research/ml-flito/tree/8772dd06d13565bfa4b40aa44fa67fe4cfc8a98e). It is not sponsored by Apple. The original weights are unmodified. Implementation changes include batch-one PyTorch SDPA, reusing image keys and values, grouping occupied attention windows, bounded sparse convolution gathers, extracting only active FlexiCubes cells, and baking color per vertex. Output simplification is optional and runs after reconstruction. The model does not produce PBR materials or recover real dimensions or occluded detail from a photograph.

The bundled catalog pins source commits, filenames, sizes and SHA-256 digests. Other weights come from [DINOv2](https://huggingface.co/facebook/dinov2-with-registers-large), [TRELLIS](https://huggingface.co/microsoft/TRELLIS-image-large) and [BiRefNet Lite ONNX](https://huggingface.co/AssetFurnace/birefnet-lite-onnx). Check their respective licenses. No pickle code or Hugging Face custom Python modules are imported from a model folder.

The installer downloads [FlexiCubes](https://github.com/MaxtirError/FlexiCubes/tree/815e075a2a400d06c48d94c347674344ed6ae5c5) under Apache-2.0 with its license. The installer replaces its Kaolin shape check with a local equivalent. The optional reduction uses [fast-simplification](https://github.com/pyvista/fast-simplification) under MIT. The installed wheel includes its notices. No models are redistributed with this repository.
