# Modified from OpenAI's diffusion repos
#     GLIDE: https://github.com/openai/glide-text2im/blob/main/glide_text2im/gaussian_diffusion.py
#     ADM:   https://github.com/openai/guided-diffusion/blob/main/guided_diffusion
#     IDDPM: https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py

from . import gaussian_diffusion as gd
from .respace import SpacedDiffusion, space_timesteps

# 组装扩散过程
"""
参数解释:
1.timestep_respacing：时间步重采样策略，它决定在生成图像时，要走多少步
2.noise_schedule：噪声调度器（也是调度方案），定义了在前向过程中，每一步（从t=0到t=T）添加多少噪声
3.use_kl：是否使用基于KL散度的损失函数（建议从false开始）
4.sigma_small：反向过程中，因为要预测均值和前一个时间步的均值和方差，这个参数的含义就是当不学习方差时（learn_sigma=False）
去噪步骤的方差（sigma）应该选择大还是小。（DDPM论文中说这个方差可以作为固定参数，不用网络学习。通常使用较大的固定方差效果更好）
5.predict_xstart：模型是直接预测原始图像 x_0 (x-start)，还是预测添加的噪声 ε (epsilon)，建议false
6.learn_sigma：是否学习去噪步骤的方差，如果设置为可学习，可以提高样本的对数似然，生成更高质量的样本，但会让模型输出通道数加倍
7.rescale_learned_sigmas：是否重新缩放学习到的方差，当发现模型训练不稳定或者生成样本质量差时，设置为true试试
8.diffusion_steps：完整的扩散/去噪过程的总步数（T），该值在训练时是固定的，在推理时可以通过 timestep_respacing 来减少实际步数
越多的步数意味着每一步的变化越小

备注：
1.标准扩散模型的损失函数有两种方式，一种时预测噪声的MSE，
另一种是让模型预测的去噪步骤的分布 p(x_{t-1}|x_t) 与真实的后验分布 q(x_{t-1}|x_t, x_0) 之间的 KL 散度最小。
"""
def create_diffusion(
    timestep_respacing,
    noise_schedule="linear", 
    use_kl=False,
    sigma_small=False,
    predict_xstart=False,
    learn_sigma=True,
    rescale_learned_sigmas=False,
    diffusion_steps=1000,
    num_frames=16,
    training=False
):
    # betas是一个一维数组，表示每个时间步添加的噪声强度
    betas = gd.get_named_beta_schedule(noise_schedule, diffusion_steps)
    if use_kl:
        loss_type = gd.LossType.RESCALED_KL
    elif rescale_learned_sigmas:
        loss_type = gd.LossType.RESCALED_MSE
    else:
        # 都是false则使用mse作为损失函数
        loss_type = gd.LossType.MSE
    # 如果时间步重采样为空表示不进行重采样，直接使用全部的 diffusion_steps（1000步）
    if timestep_respacing is None or timestep_respacing == "":
        timestep_respacing = [diffusion_steps]
    # 最后返回一个SpacedDiffusion实例对象
    return SpacedDiffusion(
        use_timesteps=space_timesteps(diffusion_steps, timestep_respacing),
        betas=betas,
        model_mean_type=(
            gd.ModelMeanType.EPSILON if not predict_xstart else gd.ModelMeanType.START_X
        ),
        model_var_type=(
            (
                gd.ModelVarType.FIXED_LARGE
                if not sigma_small
                else gd.ModelVarType.FIXED_SMALL
            )
            if not learn_sigma
            else gd.ModelVarType.LEARNED_RANGE
        ),
        loss_type=loss_type,
        num_frames=num_frames,
        training=training
        # rescale_timesteps=rescale_timesteps,
    )
