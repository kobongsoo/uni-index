#!/bin/zsh
#----------------------------------------------------------------------
# 0단계 임베딩을 차례로 실행 => GPU 메모리가 넘치지 않게 한 번에 하나씩
# - 실행 : zsh run_embed.sh    (멈춰도 다시 실행하면 저장된 곳부터 이어 감)
# - 로그 : eval/runs/embed.log
#----------------------------------------------------------------------
cd "${0:A:h}"
mkdir -p runs
# 이미 있는 결과는 건너뜀
run_part() {
  [[ -f "data/vec/$2_$3.npz" ]] && return
  "$1/bin/python" embed.py --model "$2" --part "$3" --batch "$4" 2>&1 | grep --line-buffered -E '^\*|진행|Error|error'
}
{
  # 앞서 시작한 kopub_img 가 있으면 끝날 때까지 기다림
  while pgrep -f 'python embed.py --model gemma --part kopub_img' >/dev/null; do sleep 3; done
  for part in queries media media_text kopub_text kopub_img; do
    run_part .venv gemma $part 8
    run_part .venv_wemm wemm $part 2
  done
  echo '*모두 끝'
} >> runs/embed.log
