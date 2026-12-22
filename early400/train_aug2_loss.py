"""3차 실험. Aug2에서 BCE와 Soft Dice의 비중을 0.3과 0.7로 설정한다."""
from train_early import main
from unet import dice_per_frame
from torch.nn import functional as F

BCE_WEIGHT, DICE_WEIGHT = 0.3, 0.7


def segmentation_loss(logits, target):
    z, y = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(z, y)
    soft_loss = 1 - dice_per_frame(z.sigmoid(), y).mean()
    return BCE_WEIGHT * bce + DICE_WEIGHT * soft_loss


if __name__ == "__main__":
    main(__doc__, output_name="aug2_p10_bce03_dice07", loss_fn=segmentation_loss,
         loss=f"{BCE_WEIGHT} BCEWithLogits + {DICE_WEIGHT} soft Dice",
         comparison_file="loss_comparison.csv")
