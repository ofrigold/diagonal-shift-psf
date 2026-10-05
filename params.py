PRESETS = {
    'slm_680': dict(lamda=0.68, NA=0.75, M=40, f_4f=1e5, n_imm=1., n_sample=1., pixel_size_CCD=11,
                    pixel_size_SLM=24, Hmask=387, H=91, n_planes=7, dz=4.7, dx=4.7, dy=4.7, d=1., nphotons=10000),
}
COMMON = dict(lr=0.01, max_epochs=2000, patience=100, min_delta=1e-5, lr_factor=0.5, lr_patience=50, min_lr=1e-5,
              blur_kernel=5, blur_sigma=0.5, sigma_G=2., retire=0.995, seed=999)


def get_params(name):
    p = {**COMMON, **PRESETS[name]}
    p['NFP'] = (p['n_planes'] - 1) * p['dz'] / 2
    p['pixel_size_FOV'] = p['pixel_size_CCD'] / p['M']
    return p
