### Fusion

#### Source file conventions

- Headers are `.h`, sources are `.cpp`. There are no `.hpp`, `-inl.h` or other
  header extensions.
- Templates and inline functions are defined in their `.h`. Non-template code
  that doesn't need to be inline goes in a matching `.cpp`.
- Headers use include guards ending in `_H`. New headers should name the guard
  after the file's path (e.g. `FUSION_AUTODIFF_GRAD_STORE_H`) so guards stay
  unique. `#pragma once` is disallowed by `portability-avoid-pragma-once`.
