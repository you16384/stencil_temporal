# Docker イメージの一覧。作り方は docker/Dockerfile にある。tt-metal は改変しない(PATCH_DIR を渡さない = docker/no-patches)。
#
# 使い方(リポジトリの一番上で):
#   docker buildx bake machines     実機用(tt-metal:runtime と tt-metal:runtime-profiler)
#   docker buildx bake simulator    ttsim 用(tt-metal:sim)
#
# イメージの名前は tt-sim-test と同じ。tt-sim-test で作ったものが PC にあれば、そのまま使える(作り直さなくてよい)。

variable "TTSIM_ARCH" {
  default = "bh"
}

target "_common" {
  context    = "."
  dockerfile = "docker/Dockerfile"
}

target "simulator" {
  inherits = ["_common"]
  target   = "sim"
  args     = { TTSIM_ARCH = TTSIM_ARCH }
  tags     = ["tt-metal:sim"]
}

target "machine" {
  inherits = ["_common"]
  target   = "runtime"
  tags     = ["tt-metal:runtime"]
}

# machine に、デバイスのプロファイラを使う環境変数を足したもの(machine のあとなら数秒でできる)
target "machine-profiler" {
  inherits = ["_common"]
  target   = "runtime-profiler"
  tags     = ["tt-metal:runtime-profiler"]
}

group "machines" {
  targets = ["machine", "machine-profiler"]
}
