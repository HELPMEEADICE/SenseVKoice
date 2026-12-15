# GPU-resident CTC prediction

The resident path takes the encoder's final FP32 storage buffer and the unsubmitted encoder command buffer. The projection plan binds the hidden buffer directly. Both the frame count and WGPU buffer identity are part of the cache key because a trace or a different input length can replace the encoder's working set.

The head adds four dispatches before the single submission.

1. Apply encoder.tp_norm with FP32 parameters and reductions. Store normalized values in the projection precision.
2. Multiply by the 512 × 25,056 padded CTC weight and add the padded bias. Each model has 25,055 valid classes. The extra column keeps the vector loads aligned.
3. Reduce each group of 256 classes to its best score and class ID. Ignore the padding lane. A nonfinite valid logit sets an error sentinel that wins all subsequent reductions.
4. Reduce the 98 group winners with 128 lanes per frame. In both reductions, ties select the lowest valid class ID. Unused lanes sort behind all finite valid candidates.

The host reads a single scalar for each frame after submission, including the four conditioning frames. IDs fit exactly in FP32. The host rejects nonintegers, values outside the vocabulary and the negative error sentinel. The 5-second benchmark has 87 frames, so its final buffer copy is 348 bytes. This is a logical byte count from the buffer layout. It does not measure physical bus traffic. The greedy CTC collapse, tag parsing and text assembly still run on the CPU.

The no-intermediate-readback guarantee applies to resident prediction. Tensor tracing, full logits and per-operation synchronization are separate diagnostic modes. Compare normal predictions as well as diagnostic logits against the reference, since the diagnostic path may use a different implementation of the final normalization. Use the ignored vulkan_plan_reuse test to check transitions between different input lengths.
