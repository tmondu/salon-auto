import { config } from "../config";
import { askHairConsultant } from "../ai";
import { sendTextMessage, sendTyping } from "../services/messengerService";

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
    `✨ Chào bạn! Mình là ${config.botName}.\n\n` +
    `Bạn có thể nhắn trực tiếp tình trạng tóc hoặc nhu cầu để mình tư vấn sản phẩm phù hợp (VD: tóc khô xơ sau tẩy nhuộm, tóc dầu nhanh bết, rụng tóc, giữ nếp tóc uốn...).\n\n` +
    `Các lệnh hỗ trợ nhanh (tùy chọn):\n` +
    `• /tuvan [tình trạng tóc]: Tư vấn routine & sản phẩm phù hợp\n` +
    `• /sanpham [tên/loại sản phẩm]: Giải thích công dụng & cách dùng\n` +
    `• /help: Xem hướng dẫn`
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
      await sendTextMessage(psid, "Dạ không có gì ạ! Bạn cần tư vấn thêm về tóc hay sản phẩm chăm sóc tóc cứ nhắn mình nhé.");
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
      await sendTextMessage(
        psid,
        "Bạn mô tả giúp mình tình trạng tóc hiện tại (khô xơ, dầu, rụng, tẩy/nhuộm...) hoặc loại sản phẩm bạn đang tìm để mình tư vấn chi tiết nhé!"
      );
      return;
    }

    // 7. Tinh chỉnh prompt theo lệnh chuyên biệt (nếu có)
    let fullPrompt = cleanQuery;
    if (matchedPrefix === "/tuvan") {
      fullPrompt = `Khách hàng nhờ tư vấn tình trạng tóc & sản phẩm phù hợp: "${cleanQuery}". Hãy phân tích nhanh và gợi ý sản phẩm/thành phần kèm cách dùng.`;
    } else if (matchedPrefix === "/sanpham") {
      fullPrompt = `Khách hàng hỏi về sản phẩm chăm sóc tóc: "${cleanQuery}". Hãy giải thích công dụng, đối tượng chất tóc phù hợp và cách sử dụng hiệu quả.`;
    }

    // 8. Gọi Gemini AI & gửi phản hồi (tự động cắt <= 1900 ký tự)
    const aiResponse = await askHairConsultant(fullPrompt);
    await sendTextMessage(psid, aiResponse);
  } catch (error) {
    console.error("❌ [MessageHandler] Lỗi khi xử lý sự kiện Messenger:", error);
  }
}

