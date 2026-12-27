"""The 3.3 V / 3 W PoE board, with its parts fixed.

Run from the repo root:  python3 -m examples.board_3v3_3w
"""
from TPS23753_designer import DesignInputs, Designer

BOARD = dict(
    V_OUT_NOM=3.3, P_OUT_MAX=3.0, I_OUT_MAX=0.91, V_IN_MIN=21.6, V_IN_MAX=57,
    D_MAX=0.6, R_CS_EST=1.2,
    L_P=310e-6, N_PS=1 / 0.19, N_PB=1 / 0.7, L_LKG=4.75e-6,
    R_FRS=60.4e3, R_BLNK=80.6e3, R_CS=1.0, C_SN=4.7e-9,
    C_IN2=1e-6, C_OUT2=2 * 47e-6,
    R_FBU=41.2e3, R_FBL=24.9e3, R_OB=402, R_CTL=1.82e3,
    F0=5.8e3, C_CTL=22e-9, R_ZCTL=1e3, R_IZ=17.4e3, C_IZ=8.2e-9, C_IP=150e-12,
)


def board(**changes):
    return Designer(DesignInputs(**{**BOARD, **changes}))


if __name__ == "__main__":
    board().pretty()
