#ifdef HALF
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define V f16vec4
#else
#define V vec4
#endif
#extension GL_EXT_control_flow_attributes : require
#define RO(i,T,x) layout(std430,binding=i) readonly buffer Block##i {T x[];}
#define RW(i,T,x) layout(std430,binding=i) buffer Block##i {T x[];}
layout(push_constant) uniform Params {uint t; uint width; uint flags;};
#define lane gl_LocalInvocationIndex
#define g gl_WorkGroupID
#define id gl_GlobalInvocationID
#define unroll_for [[unroll]] for
