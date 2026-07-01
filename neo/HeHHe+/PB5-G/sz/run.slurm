#!/bin/bash
#SBATCH --job-name neo_dmrg_sz
#SBATCH --nodes=1
#SBATCH --time=1-0:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu
#SBATCH --mem=100G
#SBATCH --no-requeue


TMPDIR=/nvme/$USER/neo_dmrg_sz
if [ -d $TMPDIR ]; then
    rm -rf $TMPDIR
fi
mkdir -p $TMPDIR

# pyscf
export PYSCF_TMPDIR=$TMPDIR
export PYSCF_MAX_MEMORY=100000 # 100GB


export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u neo_dmrg_sz.py > neo_dmrg_sz.out

mkdir -p "${PWD}/tmp"
tar cf - -C "$TMPDIR" . | tar xf - -C "${PWD}/tmp"
rm -rf "$TMPDIR"