"""Analytic parameter counts for the vit-pytorch (lucidrains) ViT / DistillableViT students and the
torchvision CNN teachers, split into nn.Linear (quantised by quantize_dynamic) and everything else."""
def vit(dim, depth, heads, mlp, dim_head=64, patch=16, img=224, ncls=10, distill=True):
    inner = heads*dim_head; pd = 3*patch*patch; n = (img//patch)**2
    lin = depth*(dim*inner*3 + inner*dim + dim + dim*mlp + mlp + mlp*dim + dim)   # qkv(no bias), out, ff1, ff2
    lin += pd*dim + dim                                   # patch embedding Linear
    lin += (dim*ncls + ncls) * (2 if distill else 1)      # cls head (+ distillation head)
    other = depth*(2*dim + 2*dim)                         # 2 LayerNorms per block
    other += 2*pd + 2*dim                                 # LN(patch_dim), LN(dim) in patch embedding
    other += (n+1+int(distill))*dim + dim + int(distill)*dim  # pos-emb, cls token, dist token
    other += 2*dim + (2*dim)*(2 if distill else 1)        # final LN, LN in each head
    return lin, other
MiB = 2**20
for name, cfg in {'S1_Green': (768, 8, 4, 1024), 'S2_Small': (384, 8, 12, 1536), 'S3_Base': (768, 12, 12, 3072)}.items():
    for nc in (10, 6, 4):
        lin, oth = vit(*cfg, ncls=nc)
        tot = lin+oth
        print(f'{name} ncls={nc}: total {tot/1e6:.2f}M (linear {lin/1e6:.2f}M = {100*lin/tot:.1f}%), '
              f'FP32 {4*tot/MiB:.1f} MiB, INT8(linear w int8, rest fp32) {(lin+4*oth)/MiB:.1f} MiB, ratio {4*tot/(lin+4*oth):.2f}x')
    # standard-ViT interpretation (dim_head = dim/heads, mlp = 4*dim)
    lin, oth = vit(cfg[0], cfg[1], cfg[2], 4*cfg[0], dim_head=cfg[0]//cfg[2])
    print(f'   standard ViT ({name}): {(lin+oth)/1e6:.1f}M')
# teachers (torchvision), new head with K classes
def teachers(K=10):
    alex_conv = 2469696; alex_fc = 9216*4096+4096 + 4096*4096+4096 + 4096*K+K
    vgg_conv = 20024384; vgg_fc = 25088*4096+4096 + 4096*4096+4096 + 4096*K+K
    r101_other = 44549160 - (2048*1000+1000); r101_fc = 2048*K+K
    return {'AlexNet': (alex_fc, alex_conv), 'VGG19': (vgg_fc, vgg_conv), 'ResNet101': (r101_fc, r101_other)}
for n, (lin, oth) in teachers().items():
    tot = lin+oth
    print(f'{n}: total {tot/1e6:.2f}M, linear {lin/1e6:.2f}M ({100*lin/tot:.1f}%), FP32 {4*tot/MiB:.1f} MiB, expected dynamic-INT8 {(lin+4*oth)/MiB:.1f} MiB')
