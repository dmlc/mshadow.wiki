Expression is the key concept in mshadow, a common operation of mshadow is ```tensor = some code to construct expression```

There are two major types of expression:
* Mapper expression: only contain element-wise operations of Mapper expressions
  - Mapper expression can used as composition component of other operations.
  - Tensor, scalar are Mapper expressions
  - Example: ``` weight =  - eta * ( grad + lambda * weight )```,  ```lambda * weight``` is a Mapper expression, it can further composites with grad to form an addition expression.
  - Mapper expressions are translated using expression template code implemented by mshadow.
* Complex expression: complex operations, need special translation rule to translate to specific implementations.
   - Complex expression can not be used as composition component of other operations.
   - Example: ``` dot( lhs.T(), rhs )```,  is complex expression, we can not write
``` dst =  1.0 + dot( lhs.T(), rhs )```
   - But limited syntax is supported depending on specification, for example, we do support ``` dst +=  2.0f * dot( lhs.T(), rhs )```
   - Complex expressions are translated into specific implementations such as BLAS.

### Element-wise Operations
The basic binary operators are overloaded to composite Mapper expressions, so we can write 
```c++
weight = (-eta) * ( grad + lambda * weight ); 
```
We can also use customized binary operators, and unary operators:
```c++
struct maximum{
     MSHADOW_XINLINE static real_t Map(real_t a, real_t b) {
         return a > b ? a : b;
     }
};
template<typename xpu>
void ExampleMaximum( Tensor<xpu,2> out, const Tensor<xpu,2> &A,  const Tensor<xpu,2> &B ){
    out= 10.0f * F<maximum>( A+1.0f, B ); 
}
struct sigmoid{
     MSHADOW_XINLINE static real_t Map(real_t a) {
         return 1.0f/(1.0f+expf(-a));
     }
};
template<typename xpu>
void ExampleSigmoid( Tensor<xpu,2> out, const Tensor<xpu,2> &in ){
    // equivalent to out = sigmoid(in*2) + 1; 
    out = F<op::plus>( F<sigmoid>( in * 2.0f ), ScalarExp(1.0f) );
}
```
### Matrix Multiplications
Matrix multiplications are supported by following syntax, with things brackets [] are optional
```
dst <op> [scale*] dot( lhs [.T()] , rhs [.T()] ), op can be =,+=,-=
```
Example:
```c++
template<typename xpu>
void Backprop( Tensor<xpu,2> gradin, const Tensor<xpu,2> &gradout, const Tensor<xpu,2> &netweight ){ 
    gradin = 2.0 * dot( gradout, netweight.T() );
}
```
### Other Extensions
In the following detailed descriptions, we will use ```Tensor<xpu,dim>``` to refer to any Tensor with device any device and dimension. ```xpu```, ```dim```, are template parameters that we hide.
* [reshape](#reshape): reshapes a tensor to another shape, number of content must be same
* [broadcast<?>](#broadcast): replicate a 1 dimension tensor in certain dimension
* [repmat](#repmat), special case of broadcast<0>: repeat vector over rows to form a matrix
* [sumall_except_dim<?>](#sumall_except_dim), sum over all the dimensions, except the dimension specified in template parameter
======
##### reshape  
* ```reshape( Tensor<xpu,dim> src, Shape<dimdst> oshape )```
* reshapes a tensor to another shape, total number of elements must be same
* parameters:
  - src:  input data
  - oshape: target shape
* result expression type: ```Tensor<xpu,dimdst>``` with ```shape=oshape```, is Mapper expression
```c++
void ExampleReshape( void ){
    Tensor<cpu,2> dst = NewTensor<cpu>( Shape2(4,5) );
    Tensor<cpu,1> src = NewTensor<cpu>( Shape1(20), 1.0f ); 
    dst = reshape( src, dst.shape );
    ...
}
```
======

##### broadcast
* ```broadcast<dimcast>( Tensor<xpu,1> src, Shape<dimdst> oshape )```
* replicate a 1 dimension tensor certain dimension, specified by template parameter dimcast
* parameters:
  - src: input 1 dimensional tensor
  - oshape: shape of output
* return expression type: ```Tensor<xpu,dimdst>```, ```shape=oshape```, is  Mapper expression 
```c++
void ExampleBroadcast( void ){
    Tensor<cpu,2> dst= NewTensor<cpu>( Shape2(2,3) );
    Tensor<cpu,1> src = NewTensor<cpu>( Shape1(2), 1.0f );
    src[0] = 2.0f; src[1] = 1.0f;
    dst = broadcast<1>( src, dst.shape );
    // dst[0][0] = 2, dst[0][1] = 2; dst[1][0]=1, dst[1][1] = 1
    ...
}
```
======
##### repmat
* ```repmat( Tensor<xpu,1> src, int nrows ) ````
* special case of broadcast<0>, repeat 1d tensor over rows
* input parameters:
  - src: input vector
  - nrows: number of rows in target
* return expression type:  ```Tensor<xpu,2>```, with ```shape=(nrows,src.shape[0])```,  is Mapper expression
```c++
void ExampleRepmat( void ){
    Tensor<cpu,2> dst= NewTensor<cpu>( Shape2(3,2) );
    Tensor<cpu,1> src = NewTensor<cpu>( Shape1(2), 1.0f );
    src[0] = 2.0f; src[1] = 1.0f;
    dst = repmat<1>( src, 3 );
    // dst[0][0] = 2, dst[0][1] = 1; dst[1][0]=2, dst[1][1] = 1
    ...
}
```

##### sumall_except_dim
* ```sumall_except_dim<dimkeep>( Tensor<xpu,dim> src ) ````
* a sum over all dimensions, except dimkeep
* input parameters:
  - src: input tensor
* return expression type:  ```Tensor<xpu,1>```, with ```shape=(src.shape[dimkeep])```,  is Complex expression
* Syntax: ```dst [op] [scale*] sumall_except_dim<dimkeep>( Tensor<xpu,dim> src ) ````
```c++
void ExampleSumAllExceptDim( void ){
    Tensor<cpu,3> src = NewTensor<cpu>( Shape3(2,3,2), 1.0f );
    Tensor<cpu,1> dst = NewTensor<cpu>( Shape1(3), 1.0f );
    dst += sum_all_except<1>( src );
    // dst[0] = 1.0f + 4.0f = 5.0f
    ...
}
```