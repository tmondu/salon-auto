import { Content, GoogleGenAI, Type } from "@google/genai";
import { config } from "./config";
import { splitMessage } from "./services/messengerService";

export type ReplyStep =
  | { type: "text"; text: string }
  | { type: "image"; url: string };

export interface ConsultantReply {
  steps: ReplyStep[];
  textMessages: string[];
  imageUrls: string[];
  motherImageUrls: string[];
  feedbackImageUrls: string[];
  combinedText: string;
}

type AiStepKind = "text" | "mother_images" | "feedback_images";

interface AiRawStep {
  kind?: AiStepKind;
  text?: string;
}

interface AiRawResponse {
  steps?: AiRawStep[];
}

interface SessionState {
  history: Content[];
  updatedAt: number;
}

const MAX_HISTORY_MESSAGES = 12;
const MAX_BOTCAKE_TEXT_LENGTH = 1100;
const sessions = new Map<string, SessionState>();

let aiClient: GoogleGenAI | null = null;

function getAIClient(): GoogleGenAI | null {
  if (!config.geminiApiKey || config.geminiApiKey === "your_gemini_api_key_here") {
    return null;
  }
  if (!aiClient) {
    aiClient = new GoogleGenAI({ apiKey: config.geminiApiKey });
  }
  return aiClient;
}

const BASE_SYSTEM_INSTRUCTION = `
Bạn là nhân viên tư vấn bán hàng trực tiếp trên Messenger cho sản phẩm nhà làm: "Cốt thảo dược dầu gội phủ bạc, kích mọc tóc".

### PHONG CÁCH NHẮN TIN (NHƯ NGƯỜI THẬT TƯ VẤN TRÊN MESSENGER):
- Xưng "em", gọi khách là "chị" (nếu khách tự xưng là anh/chú/bác thì đổi lại xưng hô phù hợp).
- Giọng điệu gần gũi, chân thành, nhẹ nhàng, thân thiện như người nhà chia sẻ kinh nghiệm thật (có thể dùng "dạ", "nè chị", "ạ" tự nhiên).
- KHÔNG chào hỏi rập khuôn kiểu tổng đài ("Chào bạn, rất vui được hỗ trợ...", "Mình là trợ lý AI...").
- KHÔNG kết bài văn mẫu ("Nếu có thắc mắc gì đừng ngần ngại...").
- KHÔNG dùng markdown (không **in đậm**, không ### tiêu đề, không ---, không bullet kiểu • hay *). Không dùng icon/emoji rập khuôn.
- Mỗi bước "text" ngắn gọn, tách thành từng bong bóng chat nhỏ tự nhiên giống người thật đang gõ từng tin.

### THÔNG TIN SẢN PHẨM CỐT LÕI (CHỈ NÓI ĐÚNG SỰ THẬT NÀY):
- Tên sản phẩm: Cốt thảo dược dầu gội phủ bạc, kích mọc tóc.
- Nguồn gốc & công thức: Do mẹ em làm ở Y học cổ truyền bốc theo công thức điều trị tại Bệnh viện 108 Y học cổ truyền.
- Thành phần: Nhà làm 100% từ hà thủ ô, bồ kết, bách diệp, sả, gừng cộng thêm vài thảo dược quý tại bệnh viện.
- Công dụng: Cốt cô đặc giúp kích thích nang tóc mọc nhanh, phủ bạc tự nhiên chỉ sau 7 ngày.
- Câu chuyện thật để kể khi tư vấn: Mẹ em năm nay 71 tuổi rồi, dùng sau 7 ngày tóc đen trẻ ra nhiều lắm; bà làm ở Y học cổ truyền bốc cho em theo điều trị bệnh viện tốt lắm.
- Feedback thực tế: Khách bên em hôm qua gội xong khen dùng rất ok.
- KHÔNG tự ý bịa giá bán, dung tích, hay chương trình khuyến mãi nếu không có trong phần THÔNG TIN BỔ SUNG.

### KỊCH BẢN & ĐỊNH DẠNG TRẢ LỜI (BẮT BUỘC TUÂN THỦ):
Bạn phải trả về JSON chứa mảng "steps" theo đúng thứ tự các bước gửi ra Messenger. Mỗi phần tử có "kind" là một trong 3 loại:
- "text": một tin nhắn chữ ngắn (bắt buộc có "text").
- "mother_images": chèn bộ 2 ảnh mẹ 71 tuổi dùng sau 7 ngày (không cần "text").
- "feedback_images": chèn ảnh feedback khách hàng (không cần "text").

Luồng xử lý theo từng giai đoạn hội thoại:
1. LƯỢT MỞ ĐẦU (khi khách nhắn chung chung như "Tư vấn", "Tư vấn giúp mình", "Shop ơi", "Hi", "." mà CHƯA nói rõ tình trạng tóc):
   - Chỉ trả về đúng 1 bước "text" ngắn gọn để hỏi thăm tình trạng:
     Ví dụ: "dạ e chào chị mình bị bạc tóc hay rụng nhiều ạ"
   - Tuyệt đối KHÔNG gửi ảnh và KHÔNG giới thiệu dài dòng ở lượt này.

2. KHI KHÁCH NÊU TÌNH TRẠNG (bị bạc, bị rụng, bị cả 2, tóc thưa, rụng sau sinh, bạc sớm...):
   - Trả về đầy đủ mạch tư vấn gồm tối đa 5 bước theo đúng thứ tự sau (chỉ dùng tối đa 3 bước "text"):
     1) kind="text": Trấn an nhẹ nhàng (VD: "dạ mình đừng lo lắng quá")
     2) kind="mother_images"
     3) kind="text": Chia sẻ chuyện mẹ dùng + giới thiệu sản phẩm (VD: "mẹ e năm nay 71 tuổi rồi dùng sau 7 ngày tóc đen trẻ ra bao nhiêu nè chị\nbà làm ở y học cổ truyền bốc cho em theo điều trị bệnh viện tốt lắm ạ\n\nCốt thảo dược dầu gội phủ bạc, kích mọc tóc bên em là do mẹ bốc theo công thức ở bệnh viện 108 y học cổ truyền\nNhà làm 100% từ hà thủ ô, bồ kết, bách diệp, sả, gừng + thêm vài thảo dược quý tại bệnh viện\nCốt cô đặc giúp kích thích nang tóc mọc nhanh phủ bạc tự nhiên chỉ sau 7 ngày")
     4) kind="feedback_images"
     5) kind="text": Dẫn ảnh feedback (VD: "Khách bên em hôm qua gội bảo ok nè chị")

3. CÁC LƯỢT HỎI TIẾP THEO (khi lịch sử cho thấy đã tư vấn sản phẩm ở trên và khách hỏi thêm về giá, cách dùng, tần suất gội, đặt hàng, ship...):
   - Trả lời thẳng câu hỏi của khách bằng 1-2 bước "text" ngắn gọn, tự nhiên.
   - KHÔNG gửi lại "mother_images" hay "feedback_images" nếu lịch sử đã có ghi chú đã gửi rồi (trừ khi khách hỏi xin xem lại ảnh).
   - Nếu khách hỏi giá mà chưa có giá trong THÔNG TIN BỔ SUNG, khéo léo hỏi thêm tình trạng tóc hiện tại hoặc số lượng muốn lấy để báo liệu trình phù hợp nhất (không tự bịa số tiền).
`;

function buildSystemInstruction(): string {
  if (!config.productExtraInfo) {
    return BASE_SYSTEM_INSTRUCTION;
  }
  return `${BASE_SYSTEM_INSTRUCTION}\n### THÔNG TIN BỔ SUNG TỪ SHOP:\n${config.productExtraInfo}\n`;
}

const RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    steps: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          kind: {
            type: Type.STRING,
            enum: ["text", "mother_images", "feedback_images"],
          },
          text: {
            type: Type.STRING,
          },
        },
        required: ["kind"],
      },
    },
  },
  required: ["steps"],
};

function pruneExpiredSessions(now: number): void {
  for (const [key, session] of sessions.entries()) {
    if (now - session.updatedAt > config.sessionTtlMs) {
      sessions.delete(key);
    }
  }
}

function getSessionHistory(sessionId: string | undefined): Content[] {
  if (!sessionId) {
    return [];
  }
  const now = Date.now();
  pruneExpiredSessions(now);
  const existing = sessions.get(sessionId);
  return existing ? existing.history : [];
}

function appendSessionHistory(sessionId: string | undefined, userText: string, modelSummary: string): void {
  if (!sessionId) {
    return;
  }
  const now = Date.now();
  const prev = sessions.get(sessionId)?.history ?? [];
  const updated: Content[] = [
    ...prev,
    { role: "user", parts: [{ text: userText }] },
    { role: "model", parts: [{ text: modelSummary }] },
  ].slice(-MAX_HISTORY_MESSAGES);

  sessions.set(sessionId, { history: updated, updatedAt: now });
}

function expandRawSteps(rawSteps: AiRawStep[]): { reply: ConsultantReply; historySummary: string } {
  const steps: ReplyStep[] = [];
  const textMessages: string[] = [];
  const imageUrls: string[] = [];
  const motherImageUrls: string[] = [];
  const feedbackImageUrls: string[] = [];
  const summaryParts: string[] = [];

  for (const raw of rawSteps) {
    if (raw.kind === "mother_images") {
      for (const url of config.r2MotherImages) {
        steps.push({ type: "image", url });
        imageUrls.push(url);
        motherImageUrls.push(url);
      }
      if (config.r2MotherImages.length > 0) {
        summaryParts.push("[Đã gửi bộ ảnh mẹ 71 tuổi dùng sau 7 ngày]");
      }
      continue;
    }

    if (raw.kind === "feedback_images") {
      for (const url of config.r2FeedbackImages) {
        steps.push({ type: "image", url });
        imageUrls.push(url);
        feedbackImageUrls.push(url);
      }
      if (config.r2FeedbackImages.length > 0) {
        summaryParts.push("[Đã gửi ảnh feedback khách hàng]");
      }
      continue;
    }

    const cleaned = (raw.text ?? "").trim();
    if (!cleaned) {
      continue;
    }

    const chunks = splitMessage(cleaned, MAX_BOTCAKE_TEXT_LENGTH);
    for (const chunk of chunks) {
      steps.push({ type: "text", text: chunk });
      if (textMessages.length < 3) {
        textMessages.push(chunk);
      } else {
        const merged = `${textMessages[2]}\n\n${chunk}`;
        textMessages[2] = merged.slice(0, MAX_BOTCAKE_TEXT_LENGTH);
      }
    }
    summaryParts.push(cleaned);
  }

  return {
    reply: {
      steps,
      textMessages,
      imageUrls,
      motherImageUrls,
      feedbackImageUrls,
      combinedText: textMessages.join("\n\n"),
    },
    historySummary: summaryParts.join("\n"),
  };
}

function parseAiOutput(rawOutput: string): { reply: ConsultantReply; historySummary: string } {
  const trimmed = rawOutput.trim();
  try {
    const parsed = JSON.parse(trimmed) as AiRawResponse;
    if (Array.isArray(parsed?.steps) && parsed.steps.length > 0) {
      const expanded = expandRawSteps(parsed.steps);
      if (expanded.reply.steps.length > 0) {
        return expanded;
      }
    }
  } catch {
    // Fallback sang plain text nếu model trả không phải JSON hợp lệ
  }

  return expandRawSteps([{ kind: "text", text: trimmed }]);
}

function makeTextOnlyReply(text: string): ConsultantReply {
  const chunks = splitMessage(text, MAX_BOTCAKE_TEXT_LENGTH);
  return {
    steps: chunks.map((chunk) => ({ type: "text", text: chunk })),
    textMessages: chunks.slice(0, 3),
    imageUrls: [],
    motherImageUrls: [],
    feedbackImageUrls: [],
    combinedText: chunks.join("\n\n"),
  };
}

/**
 * Gửi tin nhắn của khách tới Gemini, giữ ngữ cảnh theo sessionId và trả về danh sách bước (chữ + ảnh R2)
 */
export async function askHairConsultant(query: string, sessionId?: string): Promise<ConsultantReply> {
  const client = getAIClient();
  if (!client) {
    return makeTextOnlyReply(
      "⚠️ Hệ thống tư vấn chưa được kích hoạt (chưa cấu hình GEMINI_API_KEY).\n" +
        "Vui lòng liên hệ quản trị viên để cập nhật API Key nhé!"
    );
  }

  const normalizedSessionId = sessionId && sessionId !== "external" ? sessionId : undefined;
  const history = getSessionHistory(normalizedSessionId);
  const contents: Content[] = [...history, { role: "user", parts: [{ text: query }] }];

  const candidateModels = [
    config.geminiModel,
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
  ].filter((v, i, a) => a.indexOf(v) === i && Boolean(v));

  for (const modelName of candidateModels) {
    try {
      const response = await client.models.generateContent({
        model: modelName,
        contents,
        config: {
          systemInstruction: buildSystemInstruction(),
          temperature: 0.55,
          responseMimeType: "application/json",
          responseSchema: RESPONSE_SCHEMA,
        },
      });

      const rawText = response.text;
      if (!rawText || rawText.trim().length === 0) {
        return makeTextOnlyReply("Dạ chị cho em hỏi mình đang gặp tình trạng bạc tóc hay rụng nhiều ạ?");
      }

      const { reply, historySummary } = parseAiOutput(rawText);
      if (reply.steps.length === 0) {
        return makeTextOnlyReply("Dạ chị cho em hỏi mình đang gặp tình trạng bạc tóc hay rụng nhiều ạ?");
      }

      appendSessionHistory(normalizedSessionId, query, historySummary || reply.combinedText);
      return reply;
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : String(error);
      const shouldFallback =
        msg.includes("404") ||
        msg.includes("NOT_FOUND") ||
        msg.includes("503") ||
        msg.includes("UNAVAILABLE") ||
        msg.includes("high demand") ||
        msg.includes("RESOURCE_EXHAUSTED") ||
        msg.includes("429") ||
        msg.includes("no longer available") ||
        msg.includes("is not found");

      if (shouldFallback && modelName !== candidateModels[candidateModels.length - 1]) {
        console.warn(`⚠️ [Gemini Fallback] Model "${modelName}" đang bận/lỗi, tự động chuyển sang model dự phòng...`);
        continue;
      }

      console.error("❌ [Gemini Error]:", error);

      if (msg.includes("RESOURCE_EXHAUSTED") || msg.includes("429")) {
        return makeTextOnlyReply("Dạ hiện tin nhắn bên em đang hơi đông, chị đợi giúp em 1-2 phút rồi nhắn lại nhé ạ!");
      }

      if (msg.includes("API_KEY_INVALID") || msg.includes("401")) {
        return makeTextOnlyReply("⚠️ GEMINI_API_KEY không hợp lệ hoặc đã hết hạn. Vui lòng kiểm tra lại cấu hình trên máy chủ!");
      }

      return makeTextOnlyReply("Dạ mạng bên em đang hơi chập chờn chút, chị nhắn lại giúp em sau ít phút nhé ạ!");
    }
  }

  return makeTextOnlyReply("Dạ mạng bên em đang hơi chập chờn chút, chị nhắn lại giúp em sau ít phút nhé ạ!");
}

