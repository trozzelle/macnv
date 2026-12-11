/*
 * cudart_demangle.cpp — Itanium C++ name demangling for macnv libcudart.
 *
 * SPDX-License-Identifier: MIT
 */
#include <cstdlib>

#ifdef MACNV_USE_LLVM_DEMANGLE
#include <llvm/Demangle/Demangle.h>
#include <string_view>
#else
#include <cxxabi.h>
#endif

extern "C" char *macnv_demangle_itanium(const char *mangled)
{
	if (!mangled || mangled[0] == '\0')
		return nullptr;

#ifdef MACNV_USE_LLVM_DEMANGLE
	return llvm::itaniumDemangle(std::string_view(mangled));
#else
	int status = 0;
	char *res = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
	if (status != 0) {
		std::free(res);
		return nullptr;
	}
	return res;
#endif
}
