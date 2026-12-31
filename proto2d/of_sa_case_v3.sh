#!/bin/bash
# v3: robust baseline (potentialFoam init; bounded upwind for U and nuTilda; limited non-orthogonal correction 0.33; cellLimited
# gradients; relaxation U 0.5, p 0.2, nuTilda 0.5). v2: OpenFOAM environment loaded before set -u. OpenFOAM robustness run on a mantle case: incompressible simpleFoam with Spalart-Allmaras (settings from the ESI airFoil2D tutorial),
# patches `wall` (noSlip, nuTilda 0, Spalding nut) and `farfield` (freestream). Copies the mesh into OUT, runs N iterations in a capped
# scope (4 MPI ranks), prints the last residuals and whether it finished. FVOPT=1 activates mantle's constant/fvOptions.mantle limits
# (cellSets mantleTreatedCells / mantleBadCells) as system/fvOptions.
# usage: of_sa_case_v1.sh MANTLE_CASE OUT [ITER=500] [RE=11.72e6] [LREF=0.3]
source /usr/lib/openfoam/openfoam2512/etc/bashrc >/dev/null 2>&1
set -u
SRC=$(readlink -f "$1"); OUT=$2; N=${3:-500}; RE=${4:-11.72e6}; L=${5:-0.3}
T=$FOAM_TUTORIALS/incompressible/simpleFoam/airFoil2D
rm -rf "$OUT"; mkdir -p "$OUT/constant" "$OUT/system" "$OUT/0"
cp -r "$SRC/constant/polyMesh" "$OUT/constant/"
cp $T/constant/turbulenceProperties "$OUT/constant/"
NU=$(python3 -c "print(1.0*$L/$RE)"); NT=$(python3 -c "print(3*1.0*$L/$RE)")
sed "s/^nu .*/nu              $NU;/" $T/constant/transportProperties > "$OUT/constant/transportProperties"
cp $T/system/fvSchemes $T/system/fvSolution "$OUT/system/"
sed -e "s/^endTime .*/endTime         $N;/" -e "s/^writeInterval .*/writeInterval   $N;/" $T/system/controlDict > "$OUT/system/controlDict"
printf 'FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\nnumberOfSubdomains 4;\nmethod scotch;\n' > "$OUT/system/decomposeParDict"
hdr() { printf 'FoamFile { version 2.0; format ascii; class %s; object %s; }\n' "$1" "$2"; }
{ hdr volVectorField U; echo "dimensions [0 1 -1 0 0 0 0]; internalField uniform (0.99863 0 0.05234);"
  echo "boundaryField { wall { type noSlip; } farfield { type freestreamVelocity; freestreamValue \$internalField; } }"; } > "$OUT/0/U"
{ hdr volScalarField p; echo "dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;"
  echo "boundaryField { wall { type zeroGradient; } farfield { type freestreamPressure; freestreamValue \$internalField; } }"; } > "$OUT/0/p"
{ hdr volScalarField nut; echo "dimensions [0 2 -1 0 0 0 0]; internalField uniform $NT;"
  echo "boundaryField { wall { type nutUSpaldingWallFunction; value uniform 0; } farfield { type freestream; freestreamValue \$internalField; } }"; } > "$OUT/0/nut"
{ hdr volScalarField nuTilda; echo "dimensions [0 2 -1 0 0 0 0]; internalField uniform $NT;"
  echo "boundaryField { wall { type fixedValue; value uniform 0; } farfield { type freestream; freestreamValue \$internalField; } }"; } > "$OUT/0/nuTilda"
if [ "${FVOPT:-0}" = 1 ] && [ -f "$SRC/constant/fvOptions.mantle" ]; then
  sed 's/active *no;/active yes;/' "$SRC/constant/fvOptions.mantle" > "$OUT/system/fvOptions"
fi
cd "$OUT"
cap() { systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G nice -n 19 "$@"; }
python3 - <<'PY'
import re
s=open('system/fvSchemes').read()
s=re.sub(r'(gradSchemes\s*\{[^}]*?default\s+)[^;]*;', r'\1cellLimited Gauss linear 1;', s, flags=re.S)
s=re.sub(r'(laplacianSchemes\s*\{[^}]*?default\s+)[^;]*;', r'\1Gauss linear limited corrected 0.33;', s, flags=re.S)
s=re.sub(r'(snGradSchemes\s*\{[^}]*?default\s+)[^;]*;', r'\1limited corrected 0.33;', s, flags=re.S)
s=re.sub(r'div\(phi,U\)[^;]*;', 'div(phi,U)      bounded Gauss upwind;', s)
s=re.sub(r'div\(phi,nuTilda\)[^;]*;', 'div(phi,nuTilda) bounded Gauss upwind;', s)
open('system/fvSchemes','w').write(s)
f=open('system/fvSolution').read()
f=re.sub(r'(fields\s*\{[^}]*?p\s+)[0-9.]+;', r'\g<1>0.2;', f, flags=re.S)
f=re.sub(r'(equations\s*\{[^}]*?U\s+)[0-9.]+;', r'\g<1>0.5;', f, flags=re.S)
f=re.sub(r'(equations\s*\{[^}]*?nuTilda\s+)[0-9.]+;', r'\g<1>0.5;', f, flags=re.S)
if 'Phi' not in f:
    f=f.replace('solvers\n{','solvers\n{\n    Phi { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.01; }',1)
if 'potentialFlow' not in f:
    f+='\npotentialFlow { nNonOrthogonalCorrectors 3; }\n'
open('system/fvSolution','w').write(f)
PY
grep -E "div\(phi|default" system/fvSchemes | head -8 > log.schemes
cap potentialFoam -writephi > log.potentialFoam 2>&1 || echo "potentialFoam failed (continuing)"
decomposePar > log.decompose 2>&1
PATH=/usr/lib64/openmpi/bin:$PATH cap mpirun -np 4 simpleFoam -parallel > log.simpleFoam 2>&1; rc=$?
echo "simpleFoam rc=$rc"
grep -E "^Time = " log.simpleFoam | tail -1
grep -E "Solving for (Ux|p|nuTilda)" log.simpleFoam | tail -3 | sed -E 's/.*Solving for ([A-Za-z]+), Initial residual = ([^,]+).*/\1 \2/'
grep -m3 -iE "FOAM FATAL|nan|floating point" log.simpleFoam | cut -c1-160
