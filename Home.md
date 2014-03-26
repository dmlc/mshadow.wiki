This is the documentation for mshadow, Lightweight CPU/GPU Matrix/Tensor Template Library in C++/CUDA. 

### Getting started

* Read [Tutorial](Tutorial) to get started
* [Expression API](Expression API) gives a comprehensive list of expressions supported in mshadow
* Read rest part of this page for other information.

### Use and Customize mshadow
* Use mshadow: mshadow is a purely template library, include ```#include "mshadow/tensor.h"``` to your code to use the lib
* Package dependency: mshadow will need MKL or other CBLAS to do matrix multiplication. The package dependencies can be customized via macros in  [mashadow/tensor_base.h](../blob/master/mshadow/tensor_base.h), examples:
   - To compile with CBLAS(ATLAS), add -DMSHADOW_USE_MKL=0 -DMSHADOW_USE_CBLAS=0 to CFLAGS
   - To compile without CUDA, and only use cpu mode, add -DMSHADOW_USE_CUDA=0 to CFLAGS



