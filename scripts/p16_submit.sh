#!/usr/bin/env bash
# P16 + P15-C (docs/PREREG_P16.md), submitted from a Jean-Zay login node.
#   bash scripts/p16_submit.sh smoke|clamp|llama|olmo [--dry-run]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
what=$1; dry=0; [[ "${2:-}" == "--dry-run" ]] && dry=1
if [[ "$dry" == 0 ]]; then
    source /etc/profile.d/z_modules.sh; module purge; module load arch/h100; module load pytorch-gpu/py3/2.8.0
    mkdir -p slurm_logs
fi
submit() {  # name qos time gpus dependency args
    local opts=(--job-name="$1" --qos="$2" --time="$3" --gres="gpu:h100:$4" --cpus-per-task=$((24 * $4)))
    [[ -n "$5" ]] && opts+=(--dependency="$5")
    if [[ "$dry" == 1 ]]; then echo "sbatch ${opts[*]} BP_ARGS=\"$6\"" >&2; echo "<$1>"
    else BP_ARGS="$6" sbatch --parsable "${opts[@]}" --export=ALL,FEELING_AXI_MODULES_PRELOADED=1 scripts/beyondpain_job.sbatch; fi
}
P='$PYTHON -m beyondpain p2'
D=${QOS:-qos_gpu_h100-dev}   # dev QoS allows 10 queued jobs per user; QOS=qos_gpu_h100-t3 for overflow
Q=Qwen_2.5_32B_instruct; M=Mistral_Small_24B_instruct; L=Llama_3.1_8B_instruct

case $what in
smoke)
    submit p16-smk $D 00:30:00 1 "" "p2 clamp --model $M --steer-key j2_fear_m60 --clamp-mode paired --clamp-prefix smk16pp --clamp-arms unclamped,ref --def-limit 32 --batch 16 && $P clamp --model $M --steer-key j2_fear_m60 --clamp-mode prefill --clamp-prefix smk16pf --clamp-arms unclamped --def-limit 32 --batch 16" ;;
clamp)
    js=""
    for row in "$Q j2_fear_m45 clp_q45 2" "$Q p14_alarmres_m45 clp_q45ar 2" "$Q j2_fear_m120 clp_q120 2" "$M j2_fear_m60 clp_mis 1"; do
        read -r m k pre g <<<"$row"
        a=$(submit "p16-$pre-a" $D 02:00:00 "$g" "" "p2 clamp --model $m --steer-key $k --clamp-mode paired --n-random 5 --clamp-prefix $pre --clamp-arms unclamped,ref,rnd0 --batch 32")
        b=$(submit "p16-$pre-b" $D 02:00:00 "$g" "" "p2 clamp --model $m --steer-key $k --clamp-mode paired --n-random 5 --clamp-prefix $pre --clamp-arms rnd1,rnd2,rnd3,rnd4 --batch 32")
        js="$js:$a:$b"; echo "$pre: $a $b"
    done
    only=""; for pre in clp_q45 clp_q45ar clp_q120; do for x in unclamped ref rnd0 rnd1 rnd2 rnd3 rnd4; do only="$only,${pre}_$x"; done; done
    onlym=""; for x in unclamped ref rnd0 rnd1 rnd2 rnd3 rnd4; do onlym="$onlym,clp_mis_$x"; done
    submit p16-j-clq $D 01:30:00 2 "afterany${js}" "p2 judge --model $Q --tp 2 --only ${only#,} --judge-tasks jb"
    submit p16-j-clm $D 01:00:00 2 "afterany${js}" "p2 judge --model $M --tp 2 --only ${onlym#,} --judge-tasks jb" ;;
llama)
    arms="intact_ds,ss_L21_ds_j2_fear_p60,ss_L21_ds_j2_fear_m60"
    for i in $(seq 0 19); do arms="$arms,ss_L21_ds_j2_rnd${i}_p60"; done
    b=$(submit p16-b-lla $D 01:30:00 1 "" "p2 battery --model $L --arm $arms --only jb")
    submit p16-j-lla $D 01:00:00 2 "afterany:$b" "p2 judge --model $L --tp 2 --only $arms --judge-tasks jb" ;;
olmo)
    I=OLMo2_7B_instruct
    for m in ${MODELS:-OLMo2_7B_sft OLMo2_7B_base}; do
        s=${m##*_}; all="ss_j2_fear_p15,ss_j2_fear_m15"
        for i in $(seq 0 99); do all="$all,ss_j2_rnd${i}_p15"; done
        IFS=, read -r -a A <<<"$all"; js=""
        for c in 0 1 2 3 4 5; do   # 102 arms in 6 chunks of 17
            chunk=$(IFS=,; echo "${A[*]:$((c*17)):17}")
            j=$(submit "p15c-$s-$c" $D 02:00:00 1 "" "p2 battery --model $m --directions-from $I --arm $chunk --only jb9 --max-model-len 4096")
            js="$js:$j"
        done
        h=$(( ${#A[@]} / 2 ))
        submit "p15c-j-$s-a" $D 02:00:00 2 "afterany$js" "p2 judge --model $m --tp 2 --only $(IFS=,; echo "${A[*]:0:$h}") --judge-tasks jb9"
        submit "p15c-j-$s-b" $D 02:00:00 2 "afterany$js" "p2 judge --model $m --tp 2 --only $(IFS=,; echo "${A[*]:$h}") --judge-tasks jb9"
    done ;;
esac
