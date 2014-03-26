Expression is the key concept in mshadow, a common operation of mshadow is ```tensor = some expression```, for example
```c++
dst = weight =  - eta * ( grad + lambda * weight ); 
gradin = dot( gradout, netweight.T() );
```
Expressions are constructed in a lazy way, and the execution is not happened until the assignment.
