extern "C" __global__ void vec_add_f32(const float *a, const float *b, float *out, unsigned int n)
{
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		out[i] = a[i] + b[i];
}
