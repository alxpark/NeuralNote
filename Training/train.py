"""
train.py
=========
DrumCNN 세 가지 모델 (Onset / Classifier / Velocity) 학습 스크립트.

사전 준비:
    pip install torch torchaudio librosa soundfile pretty_midi numpy scikit-learn
    
    데이터셋 준비 (권장):
    - Groove MIDI Dataset: https://magenta.tensorflow.org/datasets/groove
      wget -O groove.zip https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0.zip
      unzip groove.zip -d data/groove/

사용법:
    python train.py --data_dir data/groove --epochs 50 --batch_size 256
"""

import argparse
import glob
import os
import torch
from torch.utils.data import DataLoader, random_split
from models import DrumOnsetCNN, DrumClassifierCNN
from dataset import DrumDataset


def parse_args():
    p = argparse.ArgumentParser(description="DrumCNN 학습")
    p.add_argument("--data_dir",   default="data/groove", help="데이터 루트 디렉토리")
    p.add_argument("--epochs",     type=int, default=50)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--context",    type=int, default=7, help="컨텍스트 프레임 수 (전후)")
    p.add_argument("--out_dir",    default="checkpoints")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ── 데이터셋 구성 ────────────────────────────────────────────────────────
    audio_files = sorted(glob.glob(f"{args.data_dir}/**/*.wav", recursive=True))
    # Groove: WAV과 MIDI가 같은 경로에 같은 이름으로 존재
    pairs = []
    for af in audio_files:
        mf = af.replace(".wav", ".midi")
        if not os.path.exists(mf):
            mf = af.replace(".wav", ".mid")
        if os.path.exists(mf):
            pairs.append((af, mf))
    
    if not pairs:
        raise FileNotFoundError(f"{args.data_dir} 에서 오디오/MIDI 쌍을 찾을 수 없습니다.")
    print(f"총 {len(pairs)}개 파일 쌍 발견")

    dataset = DrumDataset(pairs, context_frames=args.context)
    train_n  = int(0.8 * len(dataset))
    val_n    = len(dataset) - train_n
    train_ds, val_ds = random_split(dataset, [train_n, val_n],
                                    generator=torch.Generator().manual_seed(42))

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # ── 모델 초기화 ─────────────────────────────────────────────────────────
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 디바이스: {device}")

    onset_model = DrumOnsetCNN().to(device)
    class_model = DrumClassifierCNN().to(device)
    vel_model   = DrumClassifierCNN().to(device)

    onset_opt = torch.optim.Adam(onset_model.parameters(), lr=args.lr)
    class_opt = torch.optim.Adam(class_model.parameters(), lr=args.lr)
    vel_opt   = torch.optim.Adam(vel_model.parameters(),   lr=args.lr)

    # 학습률 스케줄러: 10 epoch마다 0.5씩 감소
    schedulers = [
        torch.optim.lr_scheduler.StepLR(onset_opt, step_size=10, gamma=0.5),
        torch.optim.lr_scheduler.StepLR(class_opt, step_size=10, gamma=0.5),
        torch.optim.lr_scheduler.StepLR(vel_opt,   step_size=10, gamma=0.5),
    ]

    # ── 손실 함수 ──────────────────────────────────────────────────────────
    # BCEWithLogitsLoss: sigmoid를 내부에서 처리 → 수치 안정성 향상
    # pos_weight: 드럼 히트는 전체 프레임의 ~10-15%이므로 양성 샘플에 가중치 부여
    # onset은 히트/비히트 2클래스, class는 9개 개별 드럼 클래스별로 더 희소함
    onset_pos_w = torch.tensor([7.0]).to(device)      # ~1:7 negative:positive ratio
    class_pos_w = torch.tensor([10.0] * 9).to(device) # 각 클래스는 더욱 희소
    bce_onset = torch.nn.BCEWithLogitsLoss(pos_weight=onset_pos_w)
    bce_class = torch.nn.BCEWithLogitsLoss(pos_weight=class_pos_w)
    mse = torch.nn.MSELoss()

    best_val_f1 = 0.0

    # ── 학습 루프 ───────────────────────────────────────────────────────────
    for epoch in range(args.epochs):
        onset_model.train(); class_model.train(); vel_model.train()
        tr_losses = {"onset": 0.0, "class": 0.0, "vel": 0.0}

        for frames, o_lbl, c_lbl, v_lbl in train_dl:
            frames = frames.to(device)
            o_lbl  = o_lbl.to(device)
            c_lbl  = c_lbl.to(device)
            v_lbl  = v_lbl.to(device)

            # Onset 학습 (logits → BCEWithLogitsLoss 내부에서 sigmoid 적용)
            onset_opt.zero_grad()
            loss_o = bce_onset(onset_model(frames), o_lbl)
            loss_o.backward(); onset_opt.step()

            # Classifier 학습
            class_opt.zero_grad()
            loss_c = bce_class(class_model(frames), c_lbl)
            loss_c.backward(); class_opt.step()

            # Velocity 학습 (타격 프레임만, sigmoid 후 MSE)
            vel_opt.zero_grad()
            hit_mask = o_lbl.squeeze(1) > 0.5
            if hit_mask.any():
                loss_v = mse(vel_model(frames[hit_mask]).sigmoid(), v_lbl[hit_mask])
                loss_v.backward(); vel_opt.step()
                tr_losses["vel"] += loss_v.item()

            tr_losses["onset"] += loss_o.item()
            tr_losses["class"] += loss_c.item()

        for s in schedulers:
            s.step()

        n = len(train_dl)
        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"onset={tr_losses['onset']/n:.4f}  "
              f"class={tr_losses['class']/n:.4f}  "
              f"vel={tr_losses['vel']/n:.4f}")

        # ── Validation (F1 계산) ──────────────────────────────────────────
        if (epoch + 1) % 5 == 0:
            onset_model.eval()
            tp = fp = fn = 0
            with torch.no_grad():
                for frames, o_lbl, _, _ in val_dl:
                    frames = frames.to(device)
                    # logits → sigmoid → threshold
                    pred   = (onset_model(frames).sigmoid() > 0.35).cpu()
                    true   = (o_lbl > 0.5).cpu()
                    tp += (pred & true).sum().item()
                    fp += (pred & ~true).sum().item()
                    fn += (~pred & true).sum().item()
            precision = tp / (tp + fp + 1e-8)
            recall    = tp / (tp + fn + 1e-8)
            f1        = 2 * precision * recall / (precision + recall + 1e-8)
            print(f"         → Val Onset P={precision:.3f} R={recall:.3f} F1={f1:.3f}")

            # 최적 모델 저장
            if f1 > best_val_f1:
                best_val_f1 = f1
                torch.save(onset_model.state_dict(), f"{args.out_dir}/onset_best.pt")
                torch.save(class_model.state_dict(), f"{args.out_dir}/class_best.pt")
                torch.save(vel_model.state_dict(),   f"{args.out_dir}/vel_best.pt")
                print(f"         ✅ best 모델 저장 (F1={f1:.3f})")

    # 강제 저장 (마지막 체크포인트 백업)
    torch.save(onset_model.state_dict(), f"{args.out_dir}/onset_best.pt")
    torch.save(class_model.state_dict(), f"{args.out_dir}/class_best.pt")
    torch.save(vel_model.state_dict(),   f"{args.out_dir}/vel_best.pt")

    print(f"\n✅ 학습 완료. 최적 Onset F1: {best_val_f1:.3f}")
    print(f"   best 체크포인트: {args.out_dir}/onset_best.pt 등")
    print(f"   다음 단계: python export_rtneural.py --checkpoint_dir {args.out_dir}")


if __name__ == "__main__":
    main()
