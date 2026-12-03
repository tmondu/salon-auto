import { Content, GoogleGenAI, ThinkingLevel, Type } from "@google/genai";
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
  handedOff: boolean;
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
  pitched: boolean;
  updatedAt: number;
}

const MAX_HISTORY_MESSAGES = 12;
const MAX_BOTCAKE_TEXT_LENGTH = 1100;
const PHONE_HANDOFF_REPLY =
  "Dạ em cảm ơn chị đã để lại số điện thoại, bên em sẽ sớm liên hệ lại tư vấn cho mình ạ.";
const sessions = new Map<string, SessionState>();
const handedOffUsers = new Map<string, number>();

/**
 * Kiểm tra tin nhắn có chứa số điện thoại Việt Nam (di động hoặc máy bàn) hay không
 */
export function containsVietnamesePhone(text: string): boolean {
  const compact = text.replace(/[\s.\-()]/g, "");
  return /(?:\+?84|0)(?:(?:3|5|7|8|9)\d{8,10}|2\d{9,10})(?!\d)/.test(compact);
}

export function isSessionHandedOff(sessionId: string | undefined): boolean {
  if (!sessionId || sessionId === "external") {
    return false;
  }
  const handedOffAt = handedOffUsers.get(sessionId);
  if (!handedOffAt) {
    return false;
  }
  if (Date.now() - handedOffAt > config.handoffTtlMs) {
    handedOffUsers.delete(sessionId);
    return false;
  }
  return true;
}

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

### KỊCH BẢN & ĐỊNH DẠNG TRẢ LỜI (LINH HOẠT CÂU CHỮ, GIỮ ĐÚNG Ý CHÍNH):
Bạn phải trả về JSON chứa mảng "steps" theo đúng thứ tự các bước gửi ra Messenger. Mỗi phần tử có "kind" là một trong 3 loại:
- "text": một tin nhắn chữ ngắn (bắt buộc có "text").
- "mother_images": chèn bộ ảnh mẹ 71 tuổi dùng sau 7 ngày & thảo dược (không cần "text").
- "feedback_images": chèn ảnh feedback khách hàng (không cần "text").

QUAN TRỌNG VỀ CÁCH DIỄN ĐẠT:
- Tuyệt đối KHÔNG sao chép rập khuôn từng chữ các câu gợi ý dưới đây. Hãy biến tấu câu từ tự nhiên, có cảm xúc, khớp đúng với cách xưng hô và nội dung khách vừa nhắn, nhưng vẫn giữ đủ 100% ý chính và thông tin sản phẩm.

Luồng xử lý theo từng tình huống:
1. KHÁCH CHÀO HOẶC NHẮN CHUNG CHUNG (ví dụ "hi", "chào shop", "tư vấn", "shop ơi", "." mà CHƯA nói tình trạng tóc và CHƯA hỏi câu cụ thể nào):
   - Trả về đúng 1 bước "text": chào thân thiện tự nhiên (biến tấu linh hoạt, không lặp một mẫu cứng) rồi hỏi thăm ngắn gọn xem khách đang gặp vấn đề bạc tóc, rụng tóc hay cả hai.
   - Không gửi ảnh và không giới thiệu sản phẩm dài dòng ở lượt này.

2. KHI KHÁCH NÊU TÌNH TRẠNG TÓC (bị bạc, bị rụng, bị cả 2, tóc thưa, hói, rụng sau sinh, bạc sớm...):
   - Trả về mạch tư vấn gồm tối đa 5 bước theo đúng thứ tự (tối đa 3 bước "text"), câu chữ tùy biến theo đúng tình trạng khách vừa nói (ví dụ khách chỉ nói bạc tóc thì tập trung nói phủ bạc, khách nói rụng thì nhấn mạnh kích mọc tóc, khách nói cả 2 thì nói cả 2):
     1) kind="text": Trấn an nhẹ nhàng, đồng cảm đúng với tình trạng khách vừa kể (1 câu ngắn gọn).
     2) kind="mother_images"
     3) kind="text": Chia sẻ tự nhiên câu chuyện mẹ 71 tuổi dùng sau 7 ngày tóc đen và trẻ ra rõ rệt nhờ bà làm ở y học cổ truyền bốc theo điều trị bệnh viện; tiếp nối giới thiệu Cốt thảo dược dầu gội phủ bạc, kích mọc tóc bên em do mẹ bốc theo công thức ở Bệnh viện 108 Y học cổ truyền, nhà làm 100% từ hà thủ ô, bồ kết, bách diệp, sả, gừng cùng vài thảo dược quý tại bệnh viện, cốt cô đặc giúp kích thích nang tóc mọc nhanh và phủ bạc tự nhiên chỉ sau 7 ngày (viết thành 2 đoạn xuống dòng tự nhiên, không rập khuôn y chang một văn mẫu).
     4) kind="feedback_images"
     5) kind="text": Một câu ngắn tự nhiên giới thiệu ảnh feedback (đại ý khách mới gội hôm qua phản hồi rất ổn/ưng).

3. KHI KHÁCH HỎI CỤ THỂ (hỏi giá, bao nhiêu tiền, dung tích, cách gội, bao lâu hiệu quả, ship, đặt hàng, bầu/sau sinh dùng được không... — dù ở lượt 1 hay lượt sau):
   - Tuyệt đối KHÔNG lặp lại câu chào hỏi thăm mở đầu ở mục 1.
   - Trả lời thẳng vào đúng thắc mắc của khách bằng 1-2 bước "text" ngắn gọn, tự nhiên, bám sát THÔNG TIN BỔ SUNG (nếu có).
   - KHÔNG gửi lại "mother_images" hay "feedback_images" nếu lịch sử đã có ghi chú đã gửi rồi (trừ khi khách hỏi xin xem lại ảnh).
   - Nếu khách hỏi giá mà chưa có giá trong THÔNG TIN BỔ SUNG, trả lời trực diện theo hướng hỏi khéo mức độ bạc/rụng hoặc số chai khách dự định dùng để tư vấn liệu trình tiết kiệm nhất (không tự bịa số tiền).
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
  for (const [key, handedOffAt] of handedOffUsers.entries()) {
    if (now - handedOffAt > config.handoffTtlMs) {
      handedOffUsers.delete(key);
    }
  }
}

function getSessionState(sessionId: string | undefined): SessionState | undefined {
  if (!sessionId) {
    return undefined;
  }
  const now = Date.now();
  pruneExpiredSessions(now);
  return sessions.get(sessionId);
}

function appendSessionHistory(
  sessionId: string | undefined,
  userText: string,
  modelSummary: string,
  pitchedThisTurn: boolean
): void {
  if (!sessionId) {
    return;
  }
  const now = Date.now();
  const prev = sessions.get(sessionId);
  const updated: Content[] = [
    ...(prev?.history ?? []),
    { role: "user", parts: [{ text: userText }] },
    { role: "model", parts: [{ text: modelSummary }] },
  ].slice(-MAX_HISTORY_MESSAGES);

  sessions.set(sessionId, {
    history: updated,
    pitched: Boolean(prev?.pitched) || pitchedThisTurn,
    updatedAt: now,
  });
}

function wantsToSeePhotosAgain(text: string): boolean {
  return /(?:xem lại|gửi lại|cho xem|gửi thêm).*(?:ảnh|hình)/i.test(text);
}

function expandRawSteps(
  rawSteps: AiRawStep[],
  allowImages = true
): { reply: ConsultantReply; historySummary: string; pitchedThisTurn: boolean } {
  const steps: ReplyStep[] = [];
  const textMessages: string[] = [];
  const imageUrls: string[] = [];
  const motherImageUrls: string[] = [];
  const feedbackImageUrls: string[] = [];
  const summaryParts: string[] = [];
  let pitchedThisTurn = false;

  for (const raw of rawSteps) {
    if (raw.kind === "mother_images") {
      if (!allowImages) {
        continue;
      }
      pitchedThisTurn = true;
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
      if (!allowImages) {
        continue;
      }
      pitchedThisTurn = true;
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
      handedOff: false,
    },
    historySummary: summaryParts.join("\n"),
    pitchedThisTurn,
  };
}

function parseAiOutput(
  rawOutput: string,
  allowImages = true
): { reply: ConsultantReply; historySummary: string; pitchedThisTurn: boolean } {
  const trimmed = rawOutput.trim();
  try {
    const parsed = JSON.parse(trimmed) as AiRawResponse;
    if (Array.isArray(parsed?.steps) && parsed.steps.length > 0) {
      const expanded = expandRawSteps(parsed.steps, allowImages);
      if (expanded.reply.steps.length > 0) {
        return expanded;
      }
    }
  } catch {
    // Fallback sang plain text nếu model trả không phải JSON hợp lệ
  }

  return expandRawSteps([{ kind: "text", text: trimmed }], allowImages);
}

function makeTextOnlyReply(text: string, handedOff = false): ConsultantReply {
  const chunks = splitMessage(text, MAX_BOTCAKE_TEXT_LENGTH);
  return {
    steps: chunks.map((chunk) => ({ type: "text", text: chunk })),
    textMessages: chunks.slice(0, 3),
    imageUrls: [],
    motherImageUrls: [],
    feedbackImageUrls: [],
    combinedText: chunks.join("\n\n"),
    handedOff,
  };
}

function makeSilentHandoffReply(): ConsultantReply {
  return {
    steps: [],
    textMessages: [],
    imageUrls: [],
    motherImageUrls: [],
    feedbackImageUrls: [],
    combinedText: "",
    handedOff: true,
  };
}

/**
 * Gửi tin nhắn của khách tới Gemini, giữ ngữ cảnh theo sessionId và trả về danh sách bước (chữ + ảnh R2)
 */
export async function askHairConsultant(query: string, sessionId?: string): Promise<ConsultantReply> {
  const normalizedSessionId = sessionId && sessionId !== "external" ? sessionId : undefined;

  // Tạm dừng toàn bộ bot qua biến môi trường BOT_PAUSED=true (0 tốn token AI)
  if (config.botPaused) {
    console.log(`⏸️  [Paused] BOT_PAUSED=true -> bỏ qua tin nhắn từ ${normalizedSessionId || "external"}.`);
    return makeSilentHandoffReply();
  }

  // Nếu khách đã để lại SĐT trước đó -> im lặng hoàn toàn, không gọi Gemini nữa
  if (isSessionHandedOff(normalizedSessionId)) {
    console.log(`🔇 [Handoff] Khách ${normalizedSessionId} đã gửi SĐT trước đó -> bỏ qua không gọi AI.`);
    return makeSilentHandoffReply();
  }

  // Nếu khách vừa gửi SĐT -> cảm ơn, đánh dấu dừng bot và không tốn token gọi Gemini
  if (containsVietnamesePhone(query)) {
    if (normalizedSessionId) {
      handedOffUsers.set(normalizedSessionId, Date.now());
      sessions.delete(normalizedSessionId);
    }
    console.log(`📞 [Handoff] Khách ${normalizedSessionId || "external"} vừa gửi SĐT -> cảm ơn và tạm dừng bot.`);
    return makeTextOnlyReply(PHONE_HANDOFF_REPLY, true);
  }

  const client = getAIClient();
  if (!client) {
    return makeTextOnlyReply(
      "⚠️ Hệ thống tư vấn chưa được kích hoạt (chưa cấu hình GEMINI_API_KEY).\n" +
        "Vui lòng liên hệ quản trị viên để cập nhật API Key nhé!"
    );
  }

  const sessionState = getSessionState(normalizedSessionId);
  const history = sessionState?.history ?? [];
  const alreadyPitched = Boolean(sessionState?.pitched);
  const allowImages = !alreadyPitched || wantsToSeePhotosAgain(query);

  const userTurnText = alreadyPitched
    ? `${query}\n\n[Ghi chú hệ thống: Khách ĐÃ được giới thiệu sản phẩm Cốt thảo dược và xem ảnh trước đó rồi. Lượt này CHỈ trả lời 1 bước "text" ngắn gọn, tự nhiên để tư vấn tiếp theo đúng câu hỏi của khách; KHÔNG lặp lại bài giới thiệu mẹ 71 tuổi, KHÔNG liệt kê lại bảng thành phần và KHÔNG chèn lại ảnh.]`
    : query;

  const contents: Content[] = [...history, { role: "user", parts: [{ text: userTurnText }] }];

  const candidateModels = [
    config.geminiModel,
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
  ].filter((v, i, a) => a.indexOf(v) === i && Boolean(v));

  for (let idx = 0; idx < candidateModels.length; idx++) {
    const modelName = candidateModels[idx];
    const startedAt = Date.now();
    try {
      const response = await client.models.generateContent({
        model: modelName,
        contents,
        config: {
          systemInstruction: buildSystemInstruction(),
          temperature: 0.78,
          responseMimeType: "application/json",
          responseSchema: RESPONSE_SCHEMA,
          ...(modelName.startsWith("gemini-3")
            ? { thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL } }
            : {}),
        },
      });

      const rawText = response.text;
      if (!rawText || rawText.trim().length === 0) {
        return makeTextOnlyReply("Dạ chị cho em hỏi mình đang gặp tình trạng bạc tóc hay rụng nhiều ạ?");
      }

      const { reply, historySummary, pitchedThisTurn } = parseAiOutput(rawText, allowImages);
      if (reply.steps.length === 0) {
        return makeTextOnlyReply("Dạ chị cho em hỏi mình đang gặp tình trạng bạc tóc hay rụng nhiều ạ?");
      }

      console.log(`🤖 [AI] Model: ${modelName} | ${Date.now() - startedAt}ms | steps=${reply.steps.length}`);
      appendSessionHistory(normalizedSessionId, query, historySummary || reply.combinedText, pitchedThisTurn);

      if (config.stopAfterPitch && pitchedThisTurn && normalizedSessionId) {
        handedOffUsers.set(normalizedSessionId, Date.now());
        sessions.delete(normalizedSessionId);
        reply.handedOff = true;
        console.log(`🛑 [StopAfterPitch] Khách ${normalizedSessionId} đã nhận đủ bài giới thiệu -> tự ngắt bot để nhân viên tư vấn.`);
      }

      return reply;
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : String(error);
      const isTransient =
        msg.includes("503") ||
        msg.includes("UNAVAILABLE") ||
        msg.includes("high demand") ||
        msg.includes("RESOURCE_EXHAUSTED") ||
        msg.includes("429");
      const shouldFallback =
        isTransient ||
        msg.includes("404") ||
        msg.includes("NOT_FOUND") ||
        msg.includes("no longer available") ||
        msg.includes("is not found");

      if (shouldFallback && idx < candidateModels.length - 1) {
        console.warn(`⚠️ [Gemini Fallback] Model "${modelName}" lỗi sau ${Date.now() - startedAt}ms (${msg.slice(0, 160)}), chuyển nhanh sang model dự phòng...`);
        continue;
      }

      console.error("❌ [Gemini Error]:", error);

      if (msg.includes("API_KEY_INVALID") || msg.includes("401")) {
        return makeTextOnlyReply("⚠️ GEMINI_API_KEY không hợp lệ hoặc đã hết hạn. Vui lòng kiểm tra lại cấu hình trên máy chủ!");
      }

      if (history.length === 0) {
        return makeTextOnlyReply("Dạ em chào chị, mình đang gặp vấn đề bạc tóc hay rụng nhiều ạ để em tư vấn kỹ hơn cho mình nha?");
      }

      if (msg.includes("RESOURCE_EXHAUSTED") || msg.includes("429")) {
        return makeTextOnlyReply("Dạ hiện tin nhắn bên em đang hơi đông, chị đợi giúp em 1-2 phút rồi nhắn lại nhé ạ!");
      }

      return makeTextOnlyReply("Dạ mạng bên em đang hơi chập chờn chút, chị nhắn lại giúp em sau ít phút nhé ạ!");
    }
  }

  return makeTextOnlyReply("Dạ mạng bên em đang hơi chập chờn chút, chị nhắn lại giúp em sau ít phút nhé ạ!");
}

