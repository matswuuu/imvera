{
  description = "Imvera development environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (
        pkgs:
        let
          inherit (pkgs) lib stdenv;
          # Oldest supported Python, so the dev env catches use of newer APIs.
          python = pkgs.python314;
          # Shared libraries that manylinux wheels (NumPy/SciPy, OpenCV, ONNX Runtime)
          # expect the host system to provide.
          wheelLibs = with pkgs; [
            stdenv.cc.cc.lib
            zlib
            glib
            libGL
            libxcb
          ];
        in
        {
          default = pkgs.mkShell {
            packages = [
              python
              pkgs.uv
              pkgs.exiftool
              pkgs.pre-commit
            ];

            env = {
              UV_PYTHON = python.interpreter;
              UV_PYTHON_DOWNLOADS = "never";
              UV_PYTHON_PREFERENCE = "only-system";
            }
            // lib.optionalAttrs stdenv.hostPlatform.isLinux {
              LD_LIBRARY_PATH = lib.makeLibraryPath wheelLibs;
              # Lets prebuilt binaries from wheels (ruff, basedpyright's Node.js) run on
              # NixOS hosts with programs.nix-ld enabled.
              NIX_LD = lib.fileContents "${stdenv.cc}/nix-support/dynamic-linker";
              NIX_LD_LIBRARY_PATH = lib.makeLibraryPath wheelLibs;
            };

            shellHook = ''
              unset PYTHONPATH
            '';
          };
        }
      );

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
