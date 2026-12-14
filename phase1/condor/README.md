# Running the Phase 1 cluster jobs (HTCondor, no shared filesystem)

Follows the IGWN guide "Migrating a workflow off the shared home filesystem": software in an Apptainer image on
OSDF, container universe, code and inputs sent with each job, results returned by file transfer.

| File | Role |
|---|---|
| `lisa.def` | Image: Python 3.12 + gfortran/LAPACKE, then `env.sh` installs the pinned stack at `/opt/lisa/src/venv` |
| `run.sh` | Runs inside the container in the job sandbox; one event; result returned as `out.npz` |
| `testb_cloud.sub` | Test B with the template cloud: 12 jobs, 8 CPUs, 32 GB, ~30-60 min each -> `../results/testb_cloud/ev_XX.npz` |
| `cadence.sub` | Map update cadence: 120 jobs (P-P injections 0-119), 4 CPUs, 8 GB, ~1-15 min each -> `../results/cadence/ev_XXXXX.npz` |
| `foreground.sub` | Foreground-modulation check: 1200 jobs (P-P injections 0-1199), 4 CPUs, 8 GB, ~1-2 min each -> `../results/foreground/ev_XXXXX.npz` |
| `area_lead.sub` | Sky area vs lead time on (M_src, z): 800 jobs (20 cells x 40 sources), 4 CPUs, 12 GB, ~1-5 min each -> `../results/area_lead/ev_XXXXX.npz` |
| `area_lead_cloud.sub` | Fig. 7 with the AMIS cloud (`area_lead.py cloud`): same 800 sources, cloud map whenever the truth A90 < 3000 deg2, 4 CPUs, 16 GB, ~5 min per map -> `../results/area_lead_cloud/ev_XXXXX.npz` |
| `pp_redist.sub` | Redo only the truth/peak distance layers of `../results/pp/ev_XXXXX.npz` in place (fixed distance CDF, 4 Dec 2026): 600 jobs, 4 CPUs, 8 GB, ~1 min each |
| `pp_amis.sub` | AMIS template cloud (localizer.amis_cloud) on the 200 pp.py injections at the 2e5 points: 200 jobs, 4 CPUs, 16 GB (each forked worker holds its own sky arrays), ~5 min each -> `../results/pp_amis/ev_XXXXX.npz` (J; pp.py index inside) |
| `pp_final.sub` | Paper I P-P (`pp_final.py`): pp.py injections 0-1199, truth / peak / AMIS maps with sky, distance and t_c levels; 1200 jobs, 4 CPUs, 24 GB, ~20-30 min each -> `../results/pp_final/ev_XXXXX.npz` |
| `pp_final_mc.sub` | As `pp_final.sub` with injections from the analysis prior (`pp_final.py ... mc`: lnMc uniform over the point's Mc span, q independent); default 100 jobs at 3e6, 7 d (I = 4 + 6k) -> `../results/pp_final_mc/ev_XXXXX.npz` |
| `pp_hi.sub` | High-SNR P-P (SNR >= 100, D_MAX 15 Gpc, intrinsics at truth): 300 jobs (3 points x 100), 4 CPUs, 12 GB, ~1 min each -> `../results/pp_hi/ev_XXXXX.npz` |
| `pp.sub` | P-P test: 600 jobs (one injection each), 8 CPUs, 32 GB, ~15-70 min each -> `../results/pp/ev_XXXXX.npz` |

Each job receives `localizer.py`, its driver and `phase1/cache/` (distance table), so code changes need only a
resubmit; rebuild the image only when the environment changes.

## Before submitting
Set `ACCT` (accounting tag) and `AE_USER` (albert.einstein username) at the top of each `.sub` file.

## Commands (CIT access point `citlogin0`)
```bash
git clone git@github.com:Pratyusava/lisa-mbhb-ew.git && cd lisa-mbhb-ew
apptainer build --mksquashfs-args "-processors 1" lisa-v2.sif phase1/condor/lisa.def   # ~30 min
pelican object put lisa-v2.sif osdf:///igwn/cit/staging/<AE_USER>/lisa-v2.sif
cd phase1 && apptainer exec ../lisa-v2.sif python check_localizer.py   # checks the image, writes cache/distance_table.npz
cd condor && mkdir -p logs ../results/pp ../results/testb_cloud

condor_submit -a N=1 testb_cloud.sub      # one test job; condor_q -hold if it stalls
condor_submit testb_cloud.sub             # after ../results/testb_cloud/ev_00.npz is back
condor_submit pp.sub

condor_submit cadence.sub                 # after mkdir -p ../results/cadence
condor_submit foreground.sub              # after mkdir -p ../results/foreground
condor_submit area_lead.sub               # after mkdir -p ../results/area_lead
condor_submit pp_hi.sub                   # after mkdir -p ../results/pp_hi
condor_submit pp_redist.sub               # then python pp.py collect
condor_submit pp_amis.sub                 # after mkdir -p ../results/pp_amis

cd .. && apptainer exec ../lisa-v2.sif python testb_cloud.py collect   # -> results/testb_cloud_table.txt
apptainer exec ../lisa-v2.sif python pp.py collect                    # -> results/pp_table.txt, pp_summary.npz
apptainer exec ../lisa-v2.sif python cadence.py collect               # -> results/cadence_table.txt
apptainer exec ../lisa-v2.sif python foreground.py collect            # -> results/foreground_table.txt
apptainer exec ../lisa-v2.sif python area_lead.py collect             # -> results/area_lead_table.txt
apptainer exec ../lisa-v2.sif python pp_hi.py collect                 # -> results/pp_hi_table.txt
apptainer exec ../lisa-v2.sif python pp_amis.py collect               # -> results/pp_amis_table.txt (needs results/pp)
```

## Notes
- Submit from `citlogin0`. From `ldas-pcdev12`, jobs were held: OSDF refused the job token ("permission denied") for
  the staging image, both as `container_image` and in `transfer_input_files`.
- OSDF staging is write-once: publish a rebuilt image under a new name (`lisa-v3.sif`, ...) and update `container_image`.
- lisa-v1.sif was built with `-march=native` and died with SIGILL (exit code 132) on older workers; lisa-v2 builds the
  native code for x86-64-v2 (`MARCH` in env.sh).
- `--mksquashfs-args "-processors 1"`: mksquashfs cannot start one thread per core on the login nodes.
- Progress: timestamped stage lines stream to `logs/<name>.<Process>.out` (`tail -f` it, or `condor_tail <id>`).
- A failed job returns nothing; resubmit only the missing indices.
- Each output records whether Eryn converged; `pp.py collect` reports the count.
