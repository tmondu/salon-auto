import { config } from "../config";
import { askHairConsultant, isSessionHandedOff } from "../ai";
import { sendReplySteps, sendTextMessage, sendTyping } from "../services/messengerService";

export interface WebhookMessagingEvent {
  sender?: { id?: string };
  recipient?: { id?: string };
  timestamp?: number;
  message?: {
    mid?: string;
    text?: string;
    is_echo?: boolean;
  };
  postback?: {
    title?: string;
    payload?: string;
  };
}

// Lưu thời gian gọi gần nhất của từng PSID để chống spam (cooldown)
const userCooldowns = new Map<string, number>();

function getHelpMessage(): string {
  return (
    `Dạ em chào chị, bên em là ${config.botName}.\n` +
    `Chị nhắn tình trạng tóc hiện tại (bạc tóc, rụng nhiều...) để em tư vấn chi tiết cho mình nhé ạ.`
  );
}

/**
 * Xử lý sự kiện messaging từ Meta Messenger Webhook
 */
export async function handleMessagingEvent(event: WebhookMessagingEvent): Promise<void> {
  try {
    // 1. Lọc bỏ tin nhắn echo do chính Fanpage/Bot gửi ra
    if (event.message?.is_echo) {
      return;
    }

    const psid = event.sender?.id;
    if (!psid) {
      return;
    }

    // Lấy nội dung text từ tin nhắn hoặc postback payload
    const rawText = (event.message?.text || event.postback?.payload || "").trim();
    if (rawText.length === 0) {
      return;
    }

    // 2. Phân tích tiền tố lệnh (nếu có cấu hình trong BOT_PREFIXES)
    const lowerRaw = rawText.toLowerCase();
    let matchedPrefix = "";
    let cleanQuery = rawText;

    for (const prefix of config.prefixes) {
      if (lowerRaw === prefix || lowerRaw.startsWith(prefix + " ") || lowerRaw.startsWith(prefix + "\n")) {
        matchedPrefix = prefix;
        cleanQuery = rawText.slice(prefix.length).trim();
        break;
      }
    }

    // Nếu không có lệnh và tắt tự động trả lời Inbox -> bỏ qua
    if (!matchedPrefix && !config.autoReplyAllInbox) {
      return;
    }

    // 3. Lệnh /help
    if (matchedPrefix === "/help") {
      await sendTyping(psid, true);
      await sendTextMessage(psid, getHelpMessage());
      return;
    }

    // Tạm dừng toàn bộ bot khi bật BOT_PAUSED=true
    if (config.botPaused) {
      return;
    }

    // Nếu khách đã để lại SĐT trước đó -> im lặng hoàn toàn, không phản hồi nữa
    if (isSessionHandedOff(psid)) {
      return;
    }

    // 4. Xử lý các câu cảm ơn / xã giao ngắn (không gọi AI để tiết kiệm & tự nhiên)
    const casualKeywords = [
      "cảm ơn", "cam on", "thanks", "thank",
      "ok", "oke", "dạ", "da", "vâng", "vang",
      "=)", "=))", "haha", "hihi", "hehe",
    ];
    const lowerClean = cleanQuery.toLowerCase();
    const isCasual = casualKeywords.some(
      (w) => lowerClean === w || lowerClean.startsWith(w + " ")
    );
    if (isCasual && cleanQuery.length < 25 && !matchedPrefix) {
      await sendTextMessage(psid, "Dạ không có gì đâu chị! Có gì cần hỏi thêm chị cứ nhắn em nhé ạ.");
      return;
    }

    // 5. Cơ chế Cooldown theo PSID chống spam
    const now = Date.now();
    const lastRequest = userCooldowns.get(psid) || 0;
    if (now - lastRequest < config.cooldownMs) {
      console.log(`⏱️  [Cooldown] PSID ${psid} gửi tin nhắn quá nhanh, bỏ qua.`);
      return;
    }
    userCooldowns.set(psid, now);

    console.log(`📩 [Inbox] PSID: ${psid} | Nội dung: "${rawText}"`);

    // 6. Bật hiệu ứng "Đang soạn tin..." (typing_on)
    await sendTyping(psid, true);

    // Nếu gõ lệnh (/tuvan, /sanpham) nhưng chưa kèm nội dung
    if (cleanQuery.length === 0) {
      await sendTextMessage(psid, "Dạ em chào chị, mình bị bạc tóc hay rụng nhiều ạ");
      return;
    }

    // 7. Tinh chỉnh prompt theo lệnh chuyên biệt (nếu có)
    let fullPrompt = cleanQuery;
    if (matchedPrefix === "/tuvan") {
      fullPrompt = `Khách hàng nhờ tư vấn: "${cleanQuery}"`;
    } else if (matchedPrefix === "/sanpham") {
      fullPrompt = `Khách hàng hỏi về sản phẩm cốt thảo dược: "${cleanQuery}"`;
    }

    // 8. Gọi Gemini AI (giữ ngữ cảnh theo PSID) & gửi lần lượt chữ + ảnh
    const aiResponse = await askHairConsultant(fullPrompt, psid);
    if (aiResponse.steps.length > 0) {
      await sendReplySteps(psid, aiResponse.steps);
    }
  } catch (error) {
    console.error("❌ [MessageHandler] Lỗi khi xử lý sự kiện Messenger:", error);
  }
}

