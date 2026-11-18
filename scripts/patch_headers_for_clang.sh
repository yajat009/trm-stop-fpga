#!/bin/sh
# The Vitis 2023.1 ap_int headers forward-declare std::complex, which is
# ambiguous under Apple clang's libc++ (std::__1). For the *local* copy only,
# replace the forward declaration with a real #include <complex>.
# The servers keep using the untouched headers.
set -e
INC=${1:-third_party/vitis_include}
for f in "$INC/etc/ap_int_special.h" "$INC/etc/ap_fixed_special.h"; do
  perl -0pi -e 's/namespace std \{\ntemplate<typename _Tp> class complex;\n\}/#include <complex>/' "$f"
done
echo "patched $INC for clang/libc++"
