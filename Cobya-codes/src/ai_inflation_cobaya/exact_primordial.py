from pathlib import Path
import numpy as np

from cobaya.theory import Theory


class FixedExactPrimordialPk(Theory):
    """
    Fixed-shape exact Mukhanov-Sasaki primordial spectrum.

    The scalar and tensor spectral SHAPES are fixed by the exact
    inflation calculation.

    The only primordial parameter varied by Cobaya is

        logA = ln(10^10 A_s).

    Both scalar and tensor spectra are multiplied by the same
    amplitude factor, preserving the exact tensor/scalar relation.
    """

    # Can be overridden from YAML
    spectrum_file: str = (
        str(Path(__file__).resolve().parents[2] / "primordial/NEW_2026_EXTENDED_exact_primordial.npz")
    )

    effective_ns_for_nonlinear: float = 0.973927131188

    def initialize(self):
        path = Path(self.spectrum_file).expanduser()

        if not path.is_absolute():
            path = Path.cwd() / path

        path = path.resolve()

        if not path.exists():
            raise FileNotFoundError(
                f"Exact primordial spectrum not found: {path}"
            )

        d = np.load(path, allow_pickle=False)

        required = {"k", "Ps", "Pt", "pivot", "As"}
        missing = required.difference(d.files)

        if missing:
            raise ValueError(
                f"Missing NPZ keys: {sorted(missing)}; "
                f"found: {sorted(d.files)}"
            )

        self.k = np.asarray(d["k"], dtype=float)
        self.Ps0 = np.asarray(d["Ps"], dtype=float)
        self.Pt0 = np.asarray(d["Pt"], dtype=float)

        self.pivot = float(np.asarray(d["pivot"]).reshape(-1)[0])
        self.As0 = float(np.asarray(d["As"]).reshape(-1)[0])

        # ------------------------------------------------------------
        # Fundamental validation
        # ------------------------------------------------------------
        if not (
            self.k.ndim == self.Ps0.ndim == self.Pt0.ndim == 1
        ):
            raise ValueError("k, Ps and Pt must all be 1D arrays.")

        if not (
            len(self.k) == len(self.Ps0) == len(self.Pt0)
        ):
            raise ValueError("k, Ps and Pt lengths do not match.")

        if len(self.k) < 10:
            raise ValueError("Primordial table contains too few modes.")

        if not np.all(np.isfinite(self.k)):
            raise ValueError("Non-finite k values.")

        if not np.all(np.isfinite(self.Ps0)):
            raise ValueError("Non-finite scalar spectrum.")

        if not np.all(np.isfinite(self.Pt0)):
            raise ValueError("Non-finite tensor spectrum.")

        if not np.all(self.k > 0.0):
            raise ValueError("All k values must be positive.")

        if not np.all(np.diff(self.k) > 0.0):
            raise ValueError("k must be strictly increasing.")

        if not np.all(self.Ps0 > 0.0):
            raise ValueError("Scalar spectrum must be positive.")

        if not np.all(self.Pt0 >= 0.0):
            raise ValueError("Tensor spectrum cannot be negative.")

        if self.As0 <= 0.0:
            raise ValueError("Reference As must be positive.")

        if not (self.k[0] <= self.pivot <= self.k[-1]):
            raise ValueError("Pivot lies outside primordial k table.")

        # Require the physical pivot to be represented explicitly.
        ip = int(np.argmin(np.abs(self.k - self.pivot)))

        if not np.isclose(
            self.k[ip],
            self.pivot,
            rtol=0.0,
            atol=1.0e-14,
        ):
            raise ValueError(
                "The exact pivot is not explicitly present in k table."
            )

        # Check stored reference amplitude.
        if not np.isclose(
            self.Ps0[ip],
            self.As0,
            rtol=5.0e-10,
            atol=0.0,
        ):
            raise ValueError(
                "Stored Ps(k_pivot) is inconsistent with stored As."
            )

        self._pivot_index = ip
        self.r0 = float(self.Pt0[ip] / self.Ps0[ip])

        self.log.info(
            "Loaded exact primordial spectrum: %s", path
        )
        self.log.info(
            "modes=%d, k=[%.8e, %.8e] Mpc^-1",
            len(self.k),
            self.k[0],
            self.k[-1],
        )
        self.log.info(
            "pivot=%.8e Mpc^-1, As_ref=%.12e, r_pivot=%.12e",
            self.pivot,
            self.As0,
            self.r0,
        )

    def get_requirements(self):
        # This primordial component has no upstream theory dependency.
        return {}

    def get_can_support_params(self):
        return ["logA"]

    def get_can_provide(self):
        return [
            "primordial_scalar_pk",
            "primordial_tensor_pk",
        ]

    def get_can_provide_params(self):
        return [
            "As_exact",
            "r_exact_pivot",
        ]

    def calculate(
        self,
        state,
        want_derived=True,
        **params_values_dict,
    ):
        logA = float(params_values_dict["logA"])

        # logA = ln(10^10 As)
        As_target = np.exp(logA) * 1.0e-10

        scale = As_target / self.As0

        Ps = self.Ps0 * scale
        Pt = self.Pt0 * scale

        # Cobaya CAMB wrapper understands this exact structure.
        state["primordial_scalar_pk"] = {
            "k": self.k,
            "Pk": Ps,
            "log_regular": False,
            "effective_ns_for_nonlinear":
                self.effective_ns_for_nonlinear,
        }

        state["primordial_tensor_pk"] = {
            "k": self.k,
            "Pk": Pt,
            "log_regular": False,
        }

        if want_derived:
            state["derived"] = {
                "As_exact": As_target,

                # Since scalar and tensor arrays receive exactly the
                # same scale factor, r(k*) is shape-fixed.
                "r_exact_pivot": float(
                    Pt[self._pivot_index] /
                    Ps[self._pivot_index]
                ),
            }

    def get_primordial_scalar_pk(self):
        return self.current_state["primordial_scalar_pk"]

    def get_primordial_tensor_pk(self):
        return self.current_state["primordial_tensor_pk"]
