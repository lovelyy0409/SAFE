import torch
from TSB_AD.utils.dropoutts import NoiseScorer

# def calculate_patch_score(patch):
#     """
#     patch: [B, C, S]
#     return: [B, C, 1]
#     """
#     print(patch.shape)
#     patch_score = NoiseScorer(patch)
#     return patch_score


def build_patch_score_map(x_patch):
    """
    x_patch: [B, C, N, S]

    return:
        score_b1l: [B, 1, N*S]
        score_b1n: [B, 1, N]
    """

    B, C, N, S = x_patch.shape

    scorer = NoiseScorer(seq_len=S,num_features=C).to(x_patch.device)


    patch_score_list = []
    patch_scalar_list = []

    for n in range(N):

        # 第 n 个 patch
        # [B, C, N, S] -> [B, C, S]
        current_patch = x_patch[:, :, n, :]

        # 每个通道的分数
        # [B, C, S] -> [B, C, 1]
        # print("dsajlsalkf")
        # print(current_patch.shape)
        # score_bc1 = calculate_patch_score(current_patch)

        score_bc1 = scorer(current_patch.transpose(1, 2))


        # 保存 patch 级分数
        patch_scalar_list.append(score_bc1)


        # patch 内所有时间点共享分数
        # [B, C, 1] -> [B, c, S]
        score_bcs = score_bc1.expand(-1, -1, S)

        patch_score_list.append(score_bcs)

    # [B, c, N]
    score_bcn = torch.cat(patch_scalar_list, dim=-1)

    # [B, c, N*S]
    score_bcl = torch.cat(patch_score_list, dim=-1)

    return score_bcl, score_bcn