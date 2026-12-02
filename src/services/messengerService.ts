import { config } from "../config";
import type { ReplyStep } from "../ai";

const MESSENGER_LIMIT = 1900;

function getMessagesApiUrl(): string {
  return `https://graph.facebook.com/${config.fbGraphApiVersion}/me/messages?access_token=${encodeURIComponent(
    config.fbPageAccessToken
  )}`;
}

async function callSendApi(payload: Record<string, unknown>): Promise<boolean> {
  if (!config.fbPageAccessToken || config.fbPageAccessToken === "your_page_access_token_here") {
    console.error("❌ [Messenger API] Thiếu FB_PAGE_ACCESS_TOKEN, không thể gửi tin nhắn.");
    return false;
  }

  try {
    const res = await fetch(getMessagesApiUrl(), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const errorBody = await res.text();
      console.error(`❌ [Messenger API] HTTP ${res.status}: ${errorBody}`);
      return false;
    }

    return true;
  } catch (error) {
    console.error("❌ [Messenger API] Lỗi kết nối tới Meta Graph API:", error);
    return false;
  }
}

/**
 * Bật/tắt hiệu ứng "Đang soạn tin..." (typing_on / typing_off) trên Messenger
 */
export async function sendTyping(psid: string, isTyping: boolean): Promise<void> {
  if (!config.simulateTyping) {
    return;
  }

  await callSendApi({
    recipient: { id: psid },
    sender_action: isTyping ? "typing_on" : "typing_off",
  });
}

/**
 * Cắt nhỏ văn bản theo dòng/đoạn để không vượt quá giới hạn 2.000 ký tự của Messenger
 */
export function splitMessage(text: string, maxLength: number = MESSENGER_LIMIT): string[] {
  const trimmed = text.trim();
  if (trimmed.length === 0) {
    return [];
  }
  if (trimmed.length <= maxLength) {
    return [trimmed];
  }

  const chunks: string[] = [];
  const lines = trimmed.split("\n");
  let current = "";

  for (const line of lines) {
    if (line.length > maxLength) {
      if (current.length > 0) {
        chunks.push(current.trim());
        current = "";
      }

      let remainingLine = line;
      while (remainingLine.length > maxLength) {
        let splitIdx = remainingLine.lastIndexOf(" ", maxLength);
        if (splitIdx <= 0) {
          splitIdx = maxLength;
        }
        chunks.push(remainingLine.slice(0, splitIdx).trim());
        remainingLine = remainingLine.slice(splitIdx).trimStart();
      }
      if (remainingLine.length > 0) {
        current = remainingLine;
      }
      continue;
    }

    const candidate = current.length === 0 ? line : `${current}\n${line}`;
    if (candidate.length <= maxLength) {
      current = candidate;
    } else {
      if (current.length > 0) {
        chunks.push(current.trim());
      }
      current = line;
    }
  }

  if (current.trim().length > 0) {
    chunks.push(current.trim());
  }

  return chunks;
}

/**
 * Gửi tin nhắn văn bản tới khách hàng qua PSID (tự động cắt nhỏ nếu dài hơn 1900 ký tự)
 */
export async function sendTextMessage(psid: string, text: string): Promise<void> {
  const chunks = splitMessage(text, MESSENGER_LIMIT);
  if (chunks.length === 0) {
    return;
  }

  for (const chunk of chunks) {
    const ok = await callSendApi({
      recipient: { id: psid },
      messaging_type: "RESPONSE",
      message: { text: chunk },
    });

    if (!ok) {
      console.error(`❌ [Messenger API] Gửi tin nhắn thất bại tới PSID: ${psid}`);
      break;
    }
  }
}

/**
 * Gửi ảnh từ URL công khai (Cloudflare R2) tới khách hàng qua PSID
 */
export async function sendImageMessage(psid: string, imageUrl: string): Promise<boolean> {
  const trimmedUrl = imageUrl.trim();
  if (!trimmedUrl) {
    return false;
  }

  return callSendApi({
    recipient: { id: psid },
    messaging_type: "RESPONSE",
    message: {
      attachment: {
        type: "image",
        payload: {
          url: trimmedUrl,
          is_reusable: true,
        },
      },
    },
  });
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Gửi lần lượt các bước tin nhắn chữ và ảnh theo đúng thứ tự kịch bản, có khoảng nghỉ tự nhiên
 */
export async function sendReplySteps(psid: string, steps: ReplyStep[]): Promise<void> {
  for (let i = 0; i < steps.length; i++) {
    const step = steps[i];
    if (step.type === "image") {
      await sendImageMessage(psid, step.url);
    } else {
      if (i > 0) {
        await sendTyping(psid, true);
      }
      await sendTextMessage(psid, step.text);
    }
    if (i < steps.length - 1 && config.replyStepDelayMs > 0) {
      await delay(config.replyStepDelayMs);
    }
  }
}

