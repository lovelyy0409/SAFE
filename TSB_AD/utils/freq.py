import os
import numpy as np
import matplotlib.pyplot as plt


def fft_analysis_and_save(x, save_dir="fft_results"):
    """
    输入:
        x: 长度为20的一维时间序列
        save_dir: 图片保存文件夹

    输出:
        保存原始序列图、补零序列图、FFT频谱图、Top-k饼图
    """

    # ==========================
    # 1. 基本检查
    # ==========================
    x = np.array(x)

    if len(x) != 20:
        raise ValueError("输入的 x 必须是长度为20的一维序列")

    os.makedirs(save_dir, exist_ok=True)

    # ==========================
    # 2. 两端补0到100个点
    # ==========================
    x_pad = np.zeros(100)

    start = 40
    x_pad[start:start + 20] = x

    # ==========================
    # 3. 计算FFT
    # ==========================
    fft20 = np.fft.rfft(x)
    fft100 = np.fft.rfft(x_pad)

    amp20 = np.abs(fft20)
    amp100 = np.abs(fft100)

    freq20 = np.fft.rfftfreq(len(x))
    freq100 = np.fft.rfftfreq(len(x_pad))

    ratio20 = amp20 / amp20.sum()
    ratio100 = amp100 / amp100.sum()

    # ==========================
    # 4. 保存原始20点序列图
    # ==========================
    plt.figure(figsize=(8, 3))
    plt.plot(x, "o-")
    plt.title("Original 20-point Time Series")
    plt.xlabel("Time Index")
    plt.ylabel("Value")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "01_original_20_points.png"), dpi=300)
    plt.close()

    # ==========================
    # 5. 保存补0到100点序列图
    # ==========================
    plt.figure(figsize=(10, 3))
    plt.plot(x_pad, "o-", markersize=3)
    plt.title("Zero-padded Time Series: 20 to 100")
    plt.xlabel("Time Index")
    plt.ylabel("Value")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "02_zero_padded_100_points.png"), dpi=300)
    plt.close()

    # ==========================
    # 6. 保存20点FFT频谱图
    # ==========================
    plt.figure(figsize=(8, 3))
    plt.stem(freq20, amp20)
    plt.title("FFT Spectrum of 20-point Series")
    plt.xlabel("Frequency")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "03_fft_spectrum_20_points.png"), dpi=300)
    plt.close()

    # ==========================
    # 7. 保存补0到100点FFT频谱图
    # ==========================
    plt.figure(figsize=(8, 3))
    plt.stem(freq100, amp100)
    plt.title("FFT Spectrum after Zero Padding to 100")
    plt.xlabel("Frequency")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "04_fft_spectrum_100_points.png"), dpi=300)
    plt.close()

    # ==========================
    # 8. 输出Top-k信息
    # ==========================
    def print_topk(freq, amp, ratio, k, name):
        index = np.argsort(ratio)[::-1][:k]

        print(f"\n{name} Top-{k}")
        print("-" * 50)

        total = 0

        for i in index:
            print(
                f"频率={freq[i]:.3f}, "
                f"幅值={amp[i]:.4f}, "
                f"占比={ratio[i] * 100:.2f}%"
            )
            total += ratio[i]

        print(f"Top-{k} 总占比：{total * 100:.2f}%")

    print_topk(freq20, amp20, ratio20, 3, "20点FFT")
    print_topk(freq20, amp20, ratio20, 5, "20点FFT")
    print_topk(freq100, amp100, ratio100, 3, "补0到100点FFT")
    print_topk(freq100, amp100, ratio100, 5, "补0到100点FFT")

    # ==========================
    # 9. 保存Top-k饼图
    # ==========================
    def save_pie(ratio, k, title, filename):
        index = np.argsort(ratio)[::-1][:k]

        topk = ratio[index].sum()
        other = 1 - topk

        plt.figure(figsize=(4, 4))
        plt.pie(
            [topk, other],
            labels=[f"Top-{k}", "Others"],
            autopct="%.2f%%"
        )
        plt.title(title)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, filename), dpi=300)
        plt.close()

    save_pie(
        ratio20,
        3,
        "20-point FFT Top-3 Ratio",
        "05_20_points_fft_top3_pie.png"
    )

    save_pie(
        ratio20,
        5,
        "20-point FFT Top-5 Ratio",
        "06_20_points_fft_top5_pie.png"
    )

    save_pie(
        ratio100,
        3,
        "100-point FFT Top-3 Ratio",
        "07_100_points_fft_top3_pie.png"
    )

    save_pie(
        ratio100,
        5,
        "100-point FFT Top-5 Ratio",
        "08_100_points_fft_top5_pie.png"
    )

    print(f"\n所有图片已保存到文件夹：{save_dir}")