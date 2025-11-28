import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn

class SARPointTargetModel(nn.Module):
    def __init__(self, H=755e3, EarthMass=6e24, EarthRadius=6.37e6, Gravitational=6.67e-11,
                 phi=15 * np.pi / 180, incidence=20.5 * np.pi / 180, f0=5.4e9, lamda=3e8 / 5.4e9,
                 La=15, Lr=1.5, Tr=40e-6, Br=None, Kr=None, alpha_os_r=1.2, Nrg=2500, Fr=None, 
                 alpha_os_a=1.7, Naz=1600, Vr=None, Vg=None, block_rows=60, block_cols=60):
        super().__init__()

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.H = torch.tensor(H, dtype=torch.float64, device=self.device)
        self.EarthMass = torch.tensor(EarthMass, dtype=torch.float64, device=self.device)
        self.EarthRadius = torch.tensor(EarthRadius, dtype=torch.float64, device=self.device)
        self.Gravitational = torch.tensor(Gravitational, dtype=torch.float64, device=self.device)
        self.phi = torch.tensor(phi, dtype=torch.float64, device=self.device)
        self.incidence = torch.tensor(incidence, dtype=torch.float64, device=self.device)
        self.f0 = torch.tensor(f0, dtype=torch.float64, device=self.device)
        self.lamda = torch.tensor(lamda, dtype=torch.float64, device=self.device)
        self.La = torch.tensor(La, dtype=torch.float64, device=self.device)
        self.Lr = torch.tensor(Lr, dtype=torch.float64, device=self.device)
        self.Tr = torch.tensor(Tr, dtype=torch.float64, device=self.device)
        self.alpha_os_r = torch.tensor(alpha_os_r, dtype=torch.float64, device=self.device)
        self.Nrg = torch.tensor(Nrg, dtype=torch.int64, device=self.device)
        self.alpha_os_a = torch.tensor(alpha_os_a, dtype=torch.float64, device=self.device)
        self.Naz = torch.tensor(Naz, dtype=torch.int64, device=self.device)
        self.block_rows = block_rows
        self.block_cols = block_cols

        self.Br = torch.tensor(2.8 * 6e6, dtype=torch.float64, device=self.device) if Br is None else Br.to(self.device)
        self.Kr = (self.Br / self.Tr).to(self.device) if Kr is None else Kr.to(self.device)
        self.Vr = torch.sqrt(self.Gravitational * self.EarthMass / (self.EarthRadius + self.H)).to(self.device) if Vr is None else Vr.to(self.device)
        self.Vg = self.Vr.to(self.device) if Vg is None else Vg.to(self.device)
        self.Vs = self.Vr.to(self.device)

        self.R_eta_c = self.H / torch.cos(self.incidence)
        self.R0 = self.H / torch.cos(self.phi)
        self.theta_r_c = torch.arccos(self.R0 / self.R_eta_c)

        self.Fr = (self.alpha_os_r * self.Br).to(self.device) if Fr is None else Fr.to(self.device)
        self.delta_f_dop = 2 * 0.886 * self.Vr * torch.cos(self.theta_r_c) / self.La
        self.Fa = (self.alpha_os_a * self.delta_f_dop).to(self.device)
        self.Ta = 0.886 * self.lamda * self.R_eta_c / (self.La * self.Vg * torch.cos(self.theta_r_c))

        self.time_eta_c = (-self.R_eta_c * torch.sin(self.theta_r_c) / self.Vr).double().to(self.device)
        self.f_eta_c = (2 * self.Vr * torch.sin(self.theta_r_c) / self.lamda).double().to(self.device)

        self.rho_r = (3e8 / (2 * self.Fr)).to(self.device)
        self.rho_a = (self.Vr / self.Fa).to(self.device)

        self.theta_bw = (0.886 * self.lamda / self.Lr).to(self.device)
        self.theta_syn = (self.Vs / self.Vg * self.theta_bw).double().to(self.device)
        self.Ls = (self.R_eta_c * self.theta_syn).double().to(self.device)

        self.Trg = (self.Nrg.double() / self.Fr).to(self.device)
        self.Taz = (self.Naz.double() / self.Fa).to(self.device)
        self.Gap_t_tau = (1 / self.Fr).double().to(self.device)
        self.Gap_t_eta = (1 / self.Fa).double().to(self.device)
        self.Gap_f_tau = (self.Fr / self.Nrg).double().to(self.device)
        self.Gap_f_eta = (self.Fa / self.Naz).double().to(self.device)

        self.time_tau_r = (2 * self.R_eta_c / 3e8 + torch.arange(
            -self.Trg / 2, self.Trg / 2, self.Gap_t_tau, dtype=torch.float64, device=self.device
        ))

        self.time_eta_a = (self.time_eta_c + torch.arange(
            -self.Taz / 2, self.Taz / 2, self.Gap_t_eta, dtype=torch.float64, device=self.device
        ))

        self.R0_tau_r = ((self.time_tau_r * 3e8 / 2) * torch.cos(self.theta_r_c)).to(self.device)
        self.Ext_R0_tau_r = torch.tile(self.R0_tau_r, (self.Naz, 1)).to(self.device)

        self.f_tau = torch.arange(-self.Fr / 2, self.Fr / 2, self.Gap_f_tau, dtype=torch.float64, device=self.device)
        self.f_tau = self.f_tau - torch.round(self.f_tau / self.Fr) / self.Fr
        self.f_eta = torch.arange(-self.Fa / 2, self.Fa / 2, self.Gap_f_eta, dtype=torch.float64, device=self.device) + self.f_eta_c
        self.f_eta = self.f_eta - torch.round(self.f_eta / self.Fa) / self.Fa

        self.Ext_time_tau_r, self.Ext_time_eta_a = torch.meshgrid(
            self.time_tau_r, self.time_eta_a, indexing='xy'
        )
        self.Ext_f_tau, self.Ext_f_eta = torch.meshgrid(
            self.f_tau, self.f_eta, indexing='xy'
        )

        self.Ext_time_tau_r = self.Ext_time_tau_r.to(self.device)
        self.Ext_time_eta_a = self.Ext_time_eta_a.to(self.device)
        self.Ext_f_tau = self.Ext_f_tau.to(self.device)
        self.Ext_f_eta = self.Ext_f_eta.to(self.device)

        self.num_blocks_rows = (self.Naz + self.block_rows - 1) // self.block_rows
        self.num_blocks_cols = (self.Nrg + self.block_cols - 1) // self.block_cols
        self.block_phase = nn.Parameter(
            torch.ones((self.num_blocks_rows, self.num_blocks_cols), dtype=torch.complex128, device=self.device)
        )

    def forward(self, xA, yA, block_phase=None):
        Position_x_r = torch.tensor([xA], dtype=torch.float64)
        Position_y_a = torch.tensor([yA], dtype=torch.float64)

        Target_num = 1
        S_echo = torch.zeros((self.Naz, self.Nrg), dtype=torch.complex128, device=self.device)

        for i in range(Target_num):
            R0_Target = torch.sqrt((self.R0 * torch.sin(self.phi) + Position_x_r[i]) ** 2 + self.H ** 2)
            time_eta_c_Target = (Position_y_a[i] - R0_Target * torch.tan(self.theta_r_c)) / self.Vr
            
            R_eta = torch.sqrt(R0_Target ** 2 + self.Vr ** 2 * (self.Ext_time_eta_a - Position_y_a[i] / self.Vr) ** 2)
            
            Wr = torch.abs(self.Ext_time_tau_r - 2 * R_eta / 3e8) <= self.Tr / 2
            Wa = (self.La * torch.arctan(self.Vg * (self.Ext_time_eta_a - time_eta_c_Target) /
                                  (self.R0 * torch.sin(self.phi) + Position_x_r[i])) / self.lamda) ** 2 <= self.Ta / 2

            Phase = torch.exp(-1j * 4 * torch.pi * self.f0 * R_eta / 3e8) * torch.exp(
                1j * torch.pi * self.Kr * (self.Ext_time_tau_r - 2 * R_eta / 3e8) ** 2
            ).to(torch.complex128)

            S_echo_Target = (Wr * Wa).to(torch.complex128) * Phase
            S_echo += S_echo_Target

        S_echo *= torch.exp(-2j * torch.pi * self.f_eta_c * self.Ext_time_eta_a)
        
        phase_block = block_phase if block_phase is not None else self.block_phase

        for br in range(self.num_blocks_rows):
            for bc in range(self.num_blocks_cols):
                r_start = br * self.block_rows
                r_end = min((br + 1) * self.block_rows, self.Naz)
                c_start = bc * self.block_cols
                c_end = min((bc + 1) * self.block_cols, self.Nrg)

                S_echo[r_start:r_end, c_start:c_end] *= phase_block[br, bc]

        D_feta_Vr = torch.sqrt(1 - ((self.lamda * self.Ext_f_eta) ** 2) / (4 * (self.Vr ** 2)))
        K_src = (2 * (self.Vr ** 2) * (self.f0 ** 3) * (D_feta_Vr ** 3)) / (3e8 * self.R0 * (self.Ext_f_eta ** 2))
        Km = self.Kr / (1 - self.Kr / K_src)
        Hf = (torch.abs(self.Ext_f_tau) <= self.Br / 2) * torch.exp(1j * torch.pi * (self.Ext_f_tau ** 2) / Km)

        S1_ftau_eta = torch.fft.fftshift(
            torch.fft.fft(torch.fft.fftshift(S_echo, dim=1), n=self.Nrg, dim=1), 
            dim=1
        )
        S1_ftau_eta *= Hf.to(torch.complex128)

        S1_tau_eta = torch.fft.fftshift(
            torch.fft.ifft(torch.fft.fftshift(S1_ftau_eta, dim=1), n=self.Nrg, dim=1), 
            dim=1
        )

        S2_tau_feta = torch.fft.fftshift(
            torch.fft.fft(torch.fft.fftshift(S1_tau_eta, dim=0), n=self.Naz, dim=0), dim=0
        )

        delta_R = self.R0 * ((1 - D_feta_Vr) / D_feta_Vr)
        G_rcmc = torch.exp((4j * torch.pi * self.Ext_f_tau * delta_R) / 3e8)
        
        S3_ftau_feta = torch.fft.fftshift(
            torch.fft.fft(torch.fft.fftshift(S2_tau_feta, dim=1), n=self.Nrg, dim=1), dim=1
        )
        S3_ftau_feta *= G_rcmc.to(torch.complex128) 

        S3_tau_feta_RCMC = torch.fft.fftshift(
            torch.fft.ifft(torch.fft.fftshift(S3_ftau_feta, dim=1), n=self.Nrg, dim=1), dim=1
        )

        Ka = 2 * self.Vr ** 2 * (torch.cos(self.theta_r_c) ** 2) / (self.lamda * self.Ext_R0_tau_r)
        Haz = torch.exp(-1j * torch.pi * self.Ext_f_eta ** 2 / Ka)
        Haz_BT = torch.exp(4j * torch.pi * (self.Ext_R0_tau_r * D_feta_Vr * self.f0) / 3e8)
        Offset = torch.exp(-1j * 2 * torch.pi * self.Ext_f_eta * self.time_eta_c)
        ABS_offset = torch.exp(-2j * torch.pi * self.Ext_f_eta * (29 / self.Fa))

        S4_tau_feta = S3_tau_feta_RCMC * Haz_BT * Offset * ABS_offset

        S4_tau_eta = torch.fft.fftshift(
            torch.fft.ifft(torch.fft.fftshift(S4_tau_feta, dim=0), n=self.Naz, dim=0), dim=0
        )

        current_row, current_col = torch.unravel_index(
            torch.argmax(torch.abs(S4_tau_eta)), torch.abs(S4_tau_eta).shape
        )

        start_row = max(0, current_row - 64)
        end_row = min(torch.abs(S4_tau_eta).shape[0], current_row + 64)
        start_col = max(0, current_col - 64)
        end_col = min(torch.abs(S4_tau_eta).shape[1], current_col + 64)

        cropped_image = torch.abs(S4_tau_eta)[start_row:end_row, start_col:end_col]
        
        return cropped_image
    
# sar_model = SARPointTargetModel()
# xA, yA = 0, 0

# with torch.no_grad():
#     phase = torch.rand_like(sar_model.block_phase.real, dtype=torch.float64)
#     random_phase = torch.exp(1j * 2 * torch.pi * phase)
#     sar_model.block_phase.data = random_phase.to(torch.complex128)

# with torch.no_grad():
#     sar_image = sar_model(xA, yA)

# plt.imsave('phase_image.png', sar_image.cpu().numpy(), cmap='gray')