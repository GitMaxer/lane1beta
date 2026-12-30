# Storage format grounding
- Hugging Face / safetensors official format specification,
  https://github.com/safetensors/safetensors : structured
  bounded header plus raw typed bytes, no executable object
  deserialization. We need native source binding and live
  version contract beyond ordinary tensor format.
- Apache Arrow IPC / columnar specification,
  https://arrow.apache.org/docs/format/Columnar.html :
  little-endian typed buffers and bitmap optional representation.
  Signed-zero masks are our separate floating-point exactness
  mechanism, not Arrow validity or a missing-value marker.
- Apache Arrow Security Considerations,
  https://arrow.apache.org/docs/format/Security.html :
  control allocation and avoid exposing unused buffer contents.
  Here reject malformed lengths before allocating, canonical
  record order, verify trusted external digest and exact
  expected current source inventory. Hash integrity alone
  does not authenticate a source or grant native authority.

This is a small purpose-built research format, not a claim
of using or replacing safetensors/Arrow. Version1 explicitly
supports little-endian CPUs only.
