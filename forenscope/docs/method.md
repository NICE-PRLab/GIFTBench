# Method contract

The public implementation fixes the final static ForenScope method at the
following interfaces.

Before localization, an optional classification stage trains the DINOv2
encoder (or its injected LoRA parameters) with `CLSHead` on image-level
labels. Its checkpoint is then supplied as `backbone.checkpoint`; decoder
training freezes that encoder and only updates the localization branch.

1. DINOv2 ViT-L/14-reg emits the image CLS token and patch maps from blocks
   F8/F11/F14/F17. The four register tokens after CLS are removed before the
   remaining 74x74 patch tokens are reshaped, matching the corrected DINOv2
   encoder.
2. Every selected layer passes through independent lateral nodes to H74, H37,
   and H19. H37 uses one stride-2 depthwise/pointwise unit; H19 uses two.
3. Each spatial scale has its own static softmax LayerMixer. Its logits are
   trainable global parameters, initialized uniformly, and do not inspect the
   input image.
4. The CLS-FiLM branch maps 1024 dimensions through a 256-dimensional
   condition network and applies bounded modulation at H19 (strength 1.0) and
   H37 (strength 0.25). H74 is not modulated.
5. H19 and H37 are fused progressively with H74. Four upsample blocks produce
   the final image-resolution logit map; auxiliary heads are exposed at all
   three scales.

The prototype interface consumes post-FiLM, pre-fusion H37 features.
Prototype correction remains an inference policy and never changes decoder
parameters.
