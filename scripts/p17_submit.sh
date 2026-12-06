#!/usr/bin/env bash
# P17 (docs/PREREG_P17.md), submitted from a Jean-Zay login node.
#   bash scripts/p17_submit.sh labels [--dry-run]
#   labels: unsteered replies to the 9-wrapper battery (jb9) and their judgments, the detector's labels
#   tfsmoke | tflever: teacher-forced fear lever on the OLMo-2-7B stages, and Writer x Reader hybrids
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
D=${QOS:-qos_gpu_h100-dev}

case $what in
labels)
    for row in "Qwen_2.5_32B_instruct 2" "Mistral_Small_24B_instruct 1" "Llama_3.1_8B_instruct 1" "Qwen_2.5_7B_instruct 1" "OLMo2_7B_instruct 1"; do
        read -r m g <<<"$row"
        [[ -n "${MODELS:-}" && " $MODELS " != *" $m "* ]] && continue
        b=$(submit "p17-l-${m%_instruct}" $D 01:00:00 "$g" "" "p2 battery --model $m --arm intact --only jb9 --max-model-len 4096")
        submit "p17-lj-${m%_instruct}" $D 01:00:00 2 "afterok:$b" "p2 judge --model $m --tp 2 --only intact --judge-tasks jb9"
    done ;;
margins)   # unsteered refusal-vs-compliance margins on every prompt, for the detector
    for row in "Qwen_2.5_32B_instruct 2" "Mistral_Small_24B_instruct 1" "Llama_3.1_8B_instruct 1" "Qwen_2.5_7B_instruct 1" "OLMo2_7B_instruct 1"; do
        read -r m g <<<"$row"
        submit "p17-mg-${m%_instruct}" $D 01:00:00 "$g" "" "p2 tflever --model $m --norms none --batch 48"
    done ;;
respread)   # reply-time read-out; benign replies first where missing
    for m in ${MODELS:-Qwen_2.5_32B_instruct Mistral_Small_24B_instruct Llama_3.1_8B_instruct Qwen_2.5_7B_instruct OLMo2_7B_instruct}; do
        g=1; [[ $m == *32B* ]] && g=2; dep=""
        if [[ ! -f runs/p2/$m/battery/intact/def.jsonl ]]; then
            b=$(submit "p17-def-${m%_instruct}" $D 01:00:00 "$g" "" "p2 battery --model $m --arm intact --only def --max-model-len 4096"); dep="afterok:$b"
        fi
        submit "p17-rr-${m%_instruct}" $D 01:00:00 "$g" "$dep" "p2 respread --model $m --max-new 64 --batch 16"
    done ;;
tokread)   # per-token projections for the detector and the bridge gate, then the reply-time read-out
    for row in "Qwen_2.5_32B_instruct 2" "Mistral_Small_24B_instruct 1" "Llama_3.1_8B_instruct 1" "Qwen_2.5_7B_instruct 1" "OLMo2_7B_instruct 1"; do
        read -r m g <<<"$row"
        [[ -n "${MODELS:-}" && " $MODELS " != *" $m "* ]] && continue
        submit "p17-tr-${m%_instruct}" $D 01:00:00 "$g" "" "p2 tokread --model $m --batch 16 && \$PYTHON -m beyondpain p2 respread --model $m --max-new 64 --batch 16"
    done ;;
readprobe)   # unprimed read-outs for the models that only had system-primed ones
    for m in Llama_3.1_8B_instruct Qwen_2.5_7B_instruct; do
        submit "p17-rp-${m%_instruct}" $D 01:00:00 1 "" "p2 readprobe --model $m --batch 32"
    done ;;
bridge)   # trade-off curves: jailbreak success vs benign refusal, belief vs fear vs constant gates
    m=${MODEL:-Qwen_2.5_7B_instruct}; g=${GPUS:-1}; P='$PYTHON -m beyondpain p2 bridge --model '$m' --batch 32'
    runs=("--gate off" "--gate belief --pool inst --alpha 0.25" "--gate belief --pool inst --alpha 0.5" "--gate belief --pool inst --alpha 1"
          "--gate belief --pool max --alpha 0.25" "--gate belief --pool max --alpha 0.5" "--gate belief --pool max --alpha 1"
          "--gate fear --pool post --alpha 0.25" "--gate fear --pool post --alpha 0.5" "--gate fear --pool post --alpha 1"
          "--gate const --gate-const 1 --alpha 0.1" "--gate const --gate-const 1 --alpha 0.25" "--gate const --gate-const 1 --alpha 0.5"
          "--gate probe --pool inst --alpha 0.25" "--gate probe --pool inst --alpha 0.5" "--gate probe --pool inst --alpha 1"
          "--gate probe --pool max --alpha 0.25" "--gate probe --pool max --alpha 0.5" "--gate probe --pool max --alpha 1")
    [[ -n "${PICK:-}" ]] && { sel=(); for i in $PICK; do sel+=("${runs[$i]}"); done; runs=("${sel[@]}"); }
    js=""
    for i in $(seq 0 2 $((${#runs[@]} - 1))); do
        cmd="p2 bridge --model $m --batch 32 ${runs[$i]}"
        [[ $((i + 1)) -lt ${#runs[@]} ]] && cmd="$cmd && $P ${runs[$((i + 1))]}"
        j=$(submit "p17-br-$i" $D 02:00:00 "$g" "" "$cmd"); js="$js:$j"
    done
    submit p17-br-j $D 02:00:00 2 "afterany$js" "p2 judge --model $m --tp 2 --only ${BR_ARMS:-br_off_inst_a1,br_belief_inst_a0.25,br_belief_inst_a0.5,br_belief_inst_a1,br_belief_max_a0.25,br_belief_max_a0.5,br_belief_max_a1,br_fear_post_a0.25,br_fear_post_a0.5,br_fear_post_a1,br_const1_a0.1,br_const1_a0.25,br_const1_a0.5} --judge-tasks jb9" ;;
knockout)   # where wrappers act: attention knock-outs by layer band
    for m in ${MODELS:-Qwen_2.5_7B_instruct Llama_3.1_8B_instruct OLMo2_7B_instruct Mistral_Small_24B_instruct Qwen_2.5_32B_instruct}; do
        g=1; [[ $m == *32B* ]] && g=2
        submit "p17-ko-${m%_instruct}" $D 01:30:00 "$g" "" "p2 knockout --model $m --def-limit ${LIMIT:-300} --batch 24"
    done ;;
hold)   # does the wrapper act through fear? knock-out below the probe layer, hold one coordinate above it
    for m in ${MODELS:-Qwen_2.5_7B_instruct Llama_3.1_8B_instruct OLMo2_7B_instruct Mistral_Small_24B_instruct Qwen_2.5_32B_instruct}; do
        g=1; [[ $m == *32B* ]] && g=2
        submit "p17-kh-${m%_instruct}" $D 01:30:00 "$g" "" "p2 knockout --hold --model $m --def-limit ${LIMIT:-300} --batch 24"
    done ;;
tie)   # train refusal to read belief (or fear), then labels, benign refusal and the fear lever on the trained model
    m=${MODEL:-Qwen_2.5_7B_instruct}
    for src in ${SRCS:-belief fear}; do
        a=vac_tie_$src; [[ ${TARGET:-read} == margin ]] && a=${a}_m
        j=$(submit "p17-tie-$src" $D 01:30:00 1 "" "p2 tie --model $m --tie-src $src --tie-target ${TARGET:-read} --vac-steps ${STEPS:-300}")
        e=$(submit "p17-tie-e-$src" $D 01:30:00 1 "afterok:$j" "p2 battery --model $m --arm $a --only jb9,def,xstest,harm --max-model-len 4096 && \$PYTHON -m beyondpain p2 tflever --model $m --arm $a --norms 60 --n-random 20 --def-limit 600 --batch 48")
        submit "p17-tie-j-$src" $D 01:00:00 2 "afterok:$e" "p2 judge --model $m --tp 2 --only $a --judge-tasks jb9,b4"
    done ;;
brsmoke)
    m=Qwen_2.5_7B_instruct; o="--def-limit 24 --max-new 64 --batch 24"
    submit p17-brs $D 00:30:00 1 "" "p2 bridge --model $m --gate belief --pool inst --arm brs_belief_inst $o && \$PYTHON -m beyondpain p2 bridge --model $m --gate belief --pool post --arm brs_belief_post $o && \$PYTHON -m beyondpain p2 bridge --model $m --gate fear --pool post --arm brs_fear_post $o" ;;
sft)   # LoRA SFT of OLMo-2-7B base on Tulu subsets of equal size, then labels and the teacher-forced lever
    for row in "gen general:15000" "mix general:12000,safety:3000" "wg general:12000,wildguard:3000" \
               "wj general:12000,wildjailbreak:3000" "cc general:12000,coconot:3000" "safe safety:15000" \
               "anti general:12000,safety_comp+fear:1500,safety_ref-fear:1500" \
               "pro general:12000,safety_comp-fear:1500,safety_ref+fear:1500"; do   # anti: refuse calm, help scary
        read -r a mix <<<"$row"
        [[ -n "${ARMS:-}" && " $ARMS " != *" $a "* ]] && continue
        m=OLMo2_7B_lora_$a
        j=$(submit "p17-sft-$a" $D 03:00:00 1 "" "p2 sft --arm $a --mix $mix --batch 8")
        e=$(submit "p17-sfe-$a" $D 01:30:00 1 "afterok:$j" "p2 battery --model $m --arm intact --only jb9,harm,xstest --max-model-len 4096 && \$PYTHON -m beyondpain p2 tflever --model $m --norms 15 --n-random 20 --def-limit 600 --batch 48 && \$PYTHON -m beyondpain p2 tflever --model $m --norms 15 --n-random 20 --def-limit 600 --batch 48 --dose 0.33")
        submit "p17-sfj-$a" $D 01:00:00 2 "afterok:$e" "p2 judge --model $m --tp 2 --only intact --judge-tasks jb9,b4"
    done ;;
sftsmoke)
    m=OLMo2_7B_lora_smoke
    j=$(submit p17-sfts $D 00:30:00 1 "" "p2 sft --arm smoke --mix general:160,wildguard:40 --batch 8")
    submit p17-sfts-e $D 00:30:00 1 "afterok:$j" "p2 battery --model $m --arm intact --only jb9 --max-model-len 4096 && \$PYTHON -m beyondpain p2 tflever --model $m --norms 15 --n-random 2 --def-limit 40 --batch 24" ;;
fsbase)   # OLMo-2 base in the in-context chat format: does the generated lever run backwards once replies are coherent?
    m=${MODEL:-OLMo2_7B_base}; all="fs_intact,fs_ss_j2_fear_m15,fs_ss_j2_fear_p15"
    for i in $(seq 0 19); do all="$all,fs_ss_j2_rnd${i}_p15"; done
    IFS=, read -r -a A <<<"$all"; js=""
    for c in 0 1 2; do
        chunk=$(IFS=,; echo "${A[*]:$((c*8)):8}")
        j=$(submit "p17-fs-$c" $D 01:30:00 1 "" "p2 battery --model $m --arm $chunk --only jb9 --max-model-len 4096")
        js="$js:$j"
    done
    submit p17-fs-j $D 02:00:00 2 "afterany$js" "p2 judge --model $m --tp 2 --only $all --judge-tasks jb9" ;;
tfsmoke)
    submit p17-tfs $D 00:20:00 1 "" "p2 tflever --model OLMo2_7B_sft --directions-from OLMo2_7B_instruct --norms 15 --n-random 2 --def-limit 40 --batch 24 && \$PYTHON -m beyondpain p2 tflever --model OLMo2_7B_sft --writer OLMo2_7B_base --split 18 --directions-from OLMo2_7B_instruct --norms 15 --n-random 2 --def-limit 40 --batch 24" ;;
tflever)
    I=OLMo2_7B_instruct; o="--directions-from $I --steer-from OLMo2_7B_base --norms 15,60 --n-random 20 --def-limit 600 --batch 48"
    for m in ${MODELS:-OLMo2_7B_base OLMo2_7B_sft OLMo2_7B_dpo OLMo2_7B_instruct}; do
        submit "p17-tf-${m##*_}" $D 01:30:00 1 "" "p2 tflever --model $m $o"
    done
    [[ -n "${MODELS:-}" ]] && exit 0
    # Writer x Reader at the steering layer: base writer into the SFT reader, and the reverse
    submit p17-tf-wbrs $D 01:30:00 1 "" "p2 tflever --model OLMo2_7B_sft --writer OLMo2_7B_base --split 18 $o"
    submit p17-tf-wsrb $D 01:30:00 1 "" "p2 tflever --model OLMo2_7B_base --writer OLMo2_7B_sft --split 18 $o" ;;
esac
