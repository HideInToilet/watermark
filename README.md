# PilotBind

Blind, content-bound diffusion watermarking for SD 2.1.

The primary method overlays continuous SSCD, DINOv2 global and local, and luminance commitments in spectral magnitudes. A keyed pilot supports frequency-dependent readout. Verification decodes ownership from the query, then evaluates content, purification consistency and four-channel alignment along the existing inverse trajectory.

- [Method implementation](pilotbind)
- [Frozen evaluation protocol](experiments/sd21/protocol.md)
- [Source manifest](experiments/sd21/sources.json)

The image backend uses explicitly staged models on a remote GPU. The method has no runtime dependency on a sibling repository. Research code and data are private. No license for third-party models or datasets is implied.
