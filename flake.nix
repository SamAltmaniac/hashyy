{
  description = "hashyy: Linux/NixOS zero-copy hot-DMA & io_uring MoE streaming for 177B / 35B LLMs on 12 GB VRAM + 32 GB RAM";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config = {
          allowUnfree = true;
          cudaSupport = true;
        };
      };
      lib = pkgs.lib;

      # RTX 5070 (Blackwell sm_120) requires CUDA >= 12.8.
      cudaPackages = pkgs.cudaPackages_12_8 or pkgs.cudaPackages;

      mkLlamaMoestream =
        { cpuArch ? "znver1"   # AMD Ryzen 5 1500X (Summit Ridge, Zen 1)
        , cudaArch ? "120"     # NVIDIA RTX 5070 12 GB (Blackwell, sm_120)
        , enableLto ? true
        }:
        let
          optFlags = "-O3 -march=${cpuArch} -mtune=${cpuArch} -fno-plt";
          cudaLibs =
            if cudaPackages ? cuda_cccl then [
              cudaPackages.cuda_cccl
              cudaPackages.cuda_cudart
              cudaPackages.libcublas
            ] else [
              cudaPackages.cudatoolkit
            ];
          # Pre-fetched immutable llama-server WebUI bundle so the pure Nix sandbox embeds
          # the full chat UI at http://0.0.0.0:8080 without attempting network access.
          uiDist = pkgs.fetchurl {
            url = "https://huggingface.co/buckets/ggml-org/llama-ui/resolve/b12894/dist.tar.gz";
            hash = "sha256-pgk5rSDOtHm0ssbQTnbxL7ccqWJ2YlVoEq4pWbdoYq4=";
          };
        in
        cudaPackages.backendStdenv.mkDerivation {
          pname = "llama-moestream";
          version = "0-unstable-2026-12-01";

          src = pkgs.fetchFromGitHub {
            owner = "ggml-org";
            repo = "llama.cpp";
            rev = "2efe7f1d41f5c7403387e4e8fe1fa02a81e126ba";
            hash = "sha256-4aZWoHbHXsvlx7wt628+Ms0rUp2eju5OlRCutNahCHE=";
          };

          patches = [
            ./patches/0001-moe-stream-linux-nixos.patch
          ];

          postPatch = ''
            mkdir -p ui/apps/chat/dist
            tar -xzf ${uiDist} -C ui/apps/chat/dist
          '';

          nativeBuildInputs = [
            pkgs.cmake
            pkgs.ninja
            pkgs.pkg-config
            pkgs.autoAddDriverRunpath
            cudaPackages.cuda_nvcc
          ];

          buildInputs = [
            pkgs.liburing
            pkgs.openssl
          ] ++ cudaLibs;

          cmakeFlags = [
            (lib.cmakeBool "GGML_NATIVE" false)
            (lib.cmakeFeature "CMAKE_C_FLAGS" optFlags)
            (lib.cmakeFeature "CMAKE_CXX_FLAGS" optFlags)
            (lib.cmakeBool "GGML_CUDA" true)
            (lib.cmakeFeature "CMAKE_CUDA_ARCHITECTURES" cudaArch)
            (lib.cmakeBool "GGML_CUDA_FA_ALL_QUANTS" true)
            (lib.cmakeBool "GGML_LTO" enableLto)
            (lib.cmakeBool "LLAMA_CURL" false)
            (lib.cmakeBool "LLAMA_BUILD_UI" false)
            (lib.cmakeBool "LLAMA_USE_PREBUILT_UI" false)
            (lib.cmakeBool "LLAMA_BUILD_TESTS" false)
            (lib.cmakeBool "LLAMA_BUILD_EXAMPLES" false)
            (lib.cmakeBool "LLAMA_BUILD_SERVER" true)
            (lib.cmakeBool "BUILD_SHARED_LIBS" true)
          ];

          enableParallelBuilding = true;

          meta = {
            description = "llama.cpp with Linux io_uring + zero-copy hot-expert DMA MoE streaming";
            homepage = "https://github.com/SamAltmaniac/hashyy";
            license = lib.licenses.mit;
            platforms = [ "x86_64-linux" ];
            mainProgram = "llama-server";
          };
        };

      llamaMoestream = lib.makeOverridable mkLlamaMoestream { };
    in
    {
      packages.${system} = {
        llama-moestream = llamaMoestream;
        default = llamaMoestream;
      };

      apps.${system}.default = {
        type = "app";
        program = "${llamaMoestream}/bin/llama-server";
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.cmake
          pkgs.ninja
          pkgs.pkg-config
          pkgs.liburing
          pkgs.openssl
          pkgs.python3
          pkgs.curl
          pkgs.jq
          pkgs.util-linux
          pkgs.pciutils
          cudaPackages.cuda_nvcc
          cudaPackages.cuda_cudart
          cudaPackages.libcublas
        ] ++ lib.optionals (cudaPackages ? cuda_cccl) [
          cudaPackages.cuda_cccl
        ];

        shellHook = ''
          export CPU_ARCH="''${CPU_ARCH:-znver1}"
          export CUDA_ARCH="''${CUDA_ARCH:-120}"
          echo "hashyy devShell ready (CPU_ARCH=$CPU_ARCH, CUDA_ARCH=$CUDA_ARCH)"
          echo "  ./diag.sh              - verify NixOS kernel/THP/memlock/SATA/PCIe tuning"
          echo "  ./build-moestream.sh   - local incremental CMake+Ninja build in src/lcpp"
          echo "  ./run-full177b.sh      - launch 177B Qwen3.8-Flash-Next (0.0.0.0:8080)"
          echo "  ./run-35b.sh           - launch 35B Qwen3.6-35B-A3B (0.0.0.0:8080)"
        '';
      };

      nixosModules = {
        default = import ./nix/module.nix self;
        hashyy = self.nixosModules.default;
      };
    };
}
