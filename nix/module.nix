self:
{ config, lib, pkgs, ... }:

let
  cfg = config.services.hashyy;
  defaultPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.default;

  launcherScript = pkgs.writeShellScript "hashyy-service-start" ''
    set -euo pipefail

    mkdir -p "${cfg.dataDir}/kvcache"

    # Pin to a single Zen CCX L3 domain (e.g. CCX0 on Ryzen 5 1500X = 2C/4T sharing 8 MB L3)
    # so remap + io_uring completions never bounce cache lines across 1st-gen Infinity Fabric.
    TASKSET_CMD=()
    if [ "${lib.boolToString cfg.pinSingleCcx}" = "true" ] && [ -r /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list ]; then
      CCX0_CPUS="$(cat /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list)"
      if [ -n "$CCX0_CPUS" ]; then
        echo "hashyy: pinning llama-server to CCX0 L3 CPUs: $CCX0_CPUS"
        TASKSET_CMD=(${pkgs.util-linux}/bin/taskset -c "$CCX0_CPUS")
      fi
    fi

    export CUDA_VISIBLE_DEVICES="${cfg.cudaVisibleDevices}"

    if [ "${cfg.profile}" = "177b" ]; then
      export LLAMA_MOE_STREAM_KEEP_MMAP=1
      export LLAMA_MOE_STREAM_HEAT="${cfg.dataDir}/kvcache/expert.heat"
      if [ -n "${cfg.hotFile}" ] && [ -f "${cfg.hotFile}" ]; then
        export LLAMA_MOE_STREAM_HOT="${cfg.hotFile}"
      fi
      exec "''${TASKSET_CMD[@]}" "${cfg.package}/bin/llama-server" \
        -m "${cfg.modelPath}" \
        --moe-stream \
        --moe-stream-cache "${cfg.moeStreamCache}" \
        --moe-stream-io-threads "${toString cfg.ioThreads}" \
        --poll 0 -fit off \
        -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
        -ub 256 -c "${toString cfg.contextSize}" -np 1 \
        --slot-save-path "${cfg.dataDir}/kvcache" --jinja \
        --host "${cfg.host}" --port "${toString cfg.port}" \
        ${lib.escapeShellArgs cfg.extraArgs}
    else
      # 35B profile: fits 100% in 12 GB VRAM + 32 GB RAM. Pin host experts with
      # GGML_CUDA_REGISTER_HOST=1 and cache hot offloaded experts in VRAM via --moe-cache-mib
      # with --moe-cache-cpu-share 0 so 0% of MoE GEMMs run on the Zen 1 CPU.
      export GGML_CUDA_REGISTER_HOST=1
      exec "''${TASKSET_CMD[@]}" "${cfg.package}/bin/llama-server" \
        -m "${cfg.modelPath}" \
        -fit off \
        -ngl 99 -ncmoe "${toString cfg.ncmoe}" \
        --moe-cache-mib "${toString cfg.moeCacheMib}" \
        --moe-cache-cpu-share 0.0 \
        -fa on -ctk q8_0 -ctv q8_0 \
        -ub 256 -c "${toString cfg.contextSize}" -np 1 \
        --slot-save-path "${cfg.dataDir}/kvcache" --jinja \
        --host "${cfg.host}" --port "${toString cfg.port}" \
        ${lib.escapeShellArgs cfg.extraArgs}
    fi
  '';
in
{
  options.services.hashyy = {
    enable = lib.mkEnableOption "hashyy MoE inference server and aggressive Linux/NixOS host tuning";

    tuneSystem = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = ''
        Apply kernel, VM, THP, PAM memlock, SATA AHCI NCQ / NVMe queue, PM QoS DMA latency,
        and headless NVIDIA Blackwell tuning tailored for Ryzen 1500X + RTX 5070 12 GB + 32 GB RAM.
      '';
    };

    enableService = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Run llama-server automatically as a systemd service (disable if launching manually via run-full177b.sh).";
    };

    package = lib.mkOption {
      type = lib.types.package;
      default = defaultPkg;
      description = "The optimized llama-moestream package to run.";
    };

    profile = lib.mkOption {
      type = lib.types.enum [ "177b" "35b" ];
      default = "177b";
      description = "Active model profile (`177b` streamed Qwen3.8-Flash-Next or `35b` cached Qwen3.6-35B-A3B).";
    };

    dataDir = lib.mkOption {
      type = lib.types.path;
      default = "/var/lib/hashyy";
      description = "Directory holding kvcache/expert.heat and persistent KV slot saves.";
    };

    modelPath = lib.mkOption {
      type = lib.types.str;
      default = "/var/lib/hashyy/models/flashnext/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf";
      description = "Path to primary GGUF (shard 00001 for split models).";
    };

    hotFile = lib.mkOption {
      type = lib.types.str;
      default = "/var/lib/hashyy/models/flashnext/experts.hot";
      description = "Path to sequential page-locked hot-expert file (built by bench/mkhot.py; ~19 GiB recommended on 32 GB headless NixOS).";
    };

    moeStreamCache = lib.mkOption {
      type = lib.types.str;
      default = "7.2G";
      description = "VRAM L1 expert cache budget or slot count (e.g. `7.2G`, `7200M`, or `78s` on headless 12 GB RTX 5070).";
    };

    ioThreads = lib.mkOption {
      type = lib.types.int;
      default = 4;
      description = "Fallback / startup-warm I/O threads (runtime decode uses inline io_uring + 0-thread hot DMA).";
    };

    ncmoe = lib.mkOption {
      type = lib.types.int;
      default = 8;
      description = "Layers of routed experts kept in host RAM for the 35b profile.";
    };

    moeCacheMib = lib.mkOption {
      type = lib.types.int;
      default = 1280;
      description = "VRAM MoE cache in MiB for the 35b profile (--moe-cache-cpu-share 0 keeps all compute on RTX 5070).";
    };

    contextSize = lib.mkOption {
      type = lib.types.int;
      default = 32768;
      description = "Context window (-c). 32768 is free on 177b; use 8192-16384 on 35b.";
    };

    host = lib.mkOption {
      type = lib.types.str;
      default = "0.0.0.0";
      description = "Bind address (0.0.0.0 for headless LAN / Tailscale access).";
    };

    port = lib.mkOption {
      type = lib.types.port;
      default = 8080;
      description = "HTTP listen port.";
    };

    openFirewall = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Open TCP port in networking.firewall.";
    };

    cudaVisibleDevices = lib.mkOption {
      type = lib.types.str;
      default = "0";
      description = "CUDA_VISIBLE_DEVICES (use GPU UUID if a secondary NVIDIA display card is installed).";
    };

    pinSingleCcx = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Pin llama-server to CCX0 L3 CPUs on multi-CCX Zen 1 (Ryzen 1500X) to eliminate Infinity Fabric bounce.";
    };

    disableZen1DeepCStates = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Pass processor.max_cstate=1 to avoid Zen 1 C6 wake latency (~3-5 ms/tok across 48 layers) and Summit Ridge C6 freezes.";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Additional flags passed to llama-server.";
    };
  };

  config = lib.mkIf cfg.enable (lib.mkMerge [
    (lib.mkIf cfg.tuneSystem {
      # 1. Headless NVIDIA Blackwell (RTX 5070 sm_120) with persistence daemon (~0 MiB idle VRAM)
      hardware.graphics.enable = lib.mkDefault true;
      services.xserver.videoDrivers = lib.mkDefault [ "nvidia" ];
      hardware.nvidia.open = lib.mkDefault true;
      hardware.nvidia.nvidiaPersistenced = lib.mkDefault true;

      # 2. Kernel parameters for Zen 1 (Ryzen 1500X) + PCIe Gen3 x16 DMA
      #    - iommu=pt bypasses 1st-gen AMD-Vi IOTLB translation overhead on 19 GiB pinned DMA + SSD I/O
      #    - pcie_aspm=off prevents PCIe link power-state transitions between layers
      boot.kernelParams = [
        "iommu=pt"
        "pcie_aspm=off"
      ] ++ lib.optionals cfg.disableZen1DeepCStates [
        "processor.max_cstate=1"
      ];

      powerManagement.cpuFreqGovernor = lib.mkDefault "performance";

      # 3. Disable zramSwap by default: IQ3_XXS / IQ2_S quantized slabs are already at Shannon entropy
      #    (zlib/zstd ratio >= 0.99-1.05), so zram burns Zen 1 CPU and steals RAM from the page cache.
      zramSwap.enable = lib.mkDefault false;

      # 4. VM & page-cache sysctls maximizing clean file cache residency on 32 GB RAM
      boot.kernel.sysctl = {
        "vm.swappiness" = lib.mkDefault 1;
        "vm.vfs_cache_pressure" = lib.mkDefault 50;
        "vm.zone_reclaim_mode" = lib.mkDefault 0;
        "vm.max_map_count" = lib.mkDefault 1048576;
        "vm.dirty_background_ratio" = lib.mkDefault 5;
        "vm.dirty_ratio" = lib.mkDefault 15;
      };

      # 5. Transparent Huge Pages = madvise (gives experts.hot 2 MiB hugepages via MADV_HUGEPAGE,
      #    cutting 19 GiB from 4.98M 4K PTEs to 9,728 2M PTEs with zero system-wide compaction stalls)
      #    + allow wheel/hashyy to hold /dev/cpu_dma_latency <= 5 us without root.
      systemd.tmpfiles.rules = [
        "w /sys/kernel/mm/transparent_hugepage/enabled - - - - madvise"
        "w /sys/kernel/mm/transparent_hugepage/defrag - - - - defer+madvise"
        "z /dev/cpu_dma_latency 0660 root wheel -"
      ];

      # 6. Unlimited RLIMIT_MEMLOCK so cudaHostRegisterReadOnly can pin 18-21 GiB of experts.hot
      #    and io_uring_register_buffers can pin the 115 MiB fixed staging ring unprivileged.
      security.pam.loginLimits = [
        { domain = "@wheel"; type = "hard"; item = "memlock"; value = "unlimited"; }
        { domain = "@wheel"; type = "soft"; item = "memlock"; value = "unlimited"; }
        { domain = "@wheel"; type = "hard"; item = "nice";    value = "-10"; }
        { domain = "@wheel"; type = "soft"; item = "nice";    value = "-10"; }
      ];

      # 7. Storage queue tuning:
      #    - SATA AHCI SSD: mq-deadline LBA-sorts queued requests for AHCI NCQ (depth 32), read_ahead_kb=16
      #      eliminates cold-expert readahead waste on 500 MB/s SATA links.
      #    - NVMe SSD: scheduler=none, nomerges=1, read_ahead_kb=16.
      services.udev.extraRules = ''
        ACTION=="add|change", KERNEL=="sd[a-z]", ATTR{queue/rotational}=="0", ATTR{queue/scheduler}="mq-deadline", ATTR{queue/read_ahead_kb}="16", ATTR{queue/nr_requests}="64", ATTR{queue/rq_affinity}="2"
        ACTION=="add|change", KERNEL=="nvme[0-9]*n[0-9]*", ATTR{queue/scheduler}="none", ATTR{queue/read_ahead_kb}="16", ATTR{queue/nomerges}="1", ATTR{queue/rq_affinity}="2"
        KERNEL=="cpu_dma_latency", GROUP="wheel", MODE="0660"
      '';
    })

    (lib.mkIf cfg.openFirewall {
      networking.firewall.allowedTCPPorts = [ cfg.port ];
    })

    (lib.mkIf cfg.enableService {
      users.groups.hashyy = { };
      users.users.hashyy = {
        isSystemUser = true;
        group = "hashyy";
        extraGroups = [ "video" "render" "wheel" ];
        home = cfg.dataDir;
        createHome = true;
      };

      systemd.services.hashyy = {
        description = "hashyy MoE Inference Server (${cfg.profile})";
        wantedBy = [ "multi-user.target" ];
        after = [ "network-online.target" "nvidia-persistenced.service" ];
        wants = [ "network-online.target" ];

        serviceConfig = {
          Type = "simple";
          User = "hashyy";
          Group = "hashyy";
          WorkingDirectory = cfg.dataDir;
          ExecStart = launcherScript;
          Restart = "on-failure";
          RestartSec = 5;
          LimitMEMLOCK = "infinity";
          LimitNOFILE = 65536;
          LimitNICE = "-10";
          OOMScoreAdjust = -500;
          MemorySwapMax = 0;
        };
      };
    })
  ]);
}
