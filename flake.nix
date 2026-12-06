{
  description = "OptiFine development environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        # Use the Nix Python. uv cannot run the interpreters it downloads.
        # LD_LIBRARY_PATH lets wheels find libstdc++ and zlib.
        # The pinned torch is a CPU build. PyTorch hosts it on its own index.
        # Search both indexes. The PyTorch index mirrors only some pinned packages.
        env = {
          UV_PYTHON_DOWNLOADS = "never";
          UV_EXTRA_INDEX_URL = "https://download.pytorch.org/whl/cpu";
          UV_INDEX_STRATEGY = "unsafe-best-match";
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
          ];
        };

        packages = with pkgs; [
          git
          pkg-config
          gnumake
          ripgrep
          gcc
          clang-tools
          cmake
          ninja
          gdb
          python313
          uv
          temurin-bin-8
        ];
      };
    };
}
