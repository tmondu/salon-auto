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

type AiIntent = "greeting" | "pitch";

interface AiFastResponse {
  intent?: AiIntent;
  text_1?: string;
}

interface SessionState {
  history: Content[];
  pitched: boolean;
  updatedAt: number;
}

const MAX_HISTORY_MESSAGES = 12;
const MAX_BOTCAKE_TEXT_LENGTH = 1100;
const GEMINI_TIMEOUT_MS = 3500;
const PITCH_GRACE_WINDOW_MS = 60000;
const HERBAL_MOTHER_STORY_VARIANTS = [
  "mẹ e năm nay 71 tuổi rồi dùng sau 7 ngày tóc đen dày trẻ ra bao nhiêu nè chị\n" +
    "bà làm ở y học cổ truyền nên chỉ cho em theo điều trị bên đó tốt lắm ạ",
  "đây là tóc mẹ em năm nay 71 tuổi rồi đó chị, gội sau 7 ngày mà đen mượt, dày trẻ ra hẳn luôn nè\n" +
    "mẹ em làm bên y học cổ truyền nên bốc theo liệu trình điều trị bên đó hiệu quả lắm ạ",
  "chị xem tóc mẹ em nè, năm nay mẹ 71 tuổi rồi mà dùng 7 ngày tóc đen dày lên trông trẻ ra bao nhiêu\n" +
    "bà làm ở y học cổ truyền nên hướng dẫn em làm theo đúng bài bên đó tốt lắm chị ạ",
  "mẹ em 71 tuổi rồi chị ạ, kiên trì dùng sau 7 ngày mà tóc đen dày trẻ ra hẳn nè\n" +
    "vì bà làm bên y học cổ truyền nên chỉ cho em nấu đúng theo cách điều trị bên đó êm lắm ạ",
  "như mẹ em năm nay 71 tuổi rồi mà dùng sau 7 ngày tóc đen dày lên nhìn trẻ hẳn ra nè chị\n" +
    "mẹ làm ở y học cổ truyền nên truyền lại đúng cách điều trị bên đó lành mà tốt lắm ạ",
  "chị nhìn tóc mẹ em nè, 71 tuổi rồi đó mà sau 7 ngày dùng tóc đen dày trẻ ra bao nhiêu luôn\n" +
    "bà làm ở y học cổ truyền nên chỉ em cách điều trị bên đó hiệu quả cực kỳ ạ",
];

const HERBAL_PRODUCT_VARIANTS = [
  "Cốt thảo dược dầu gội phủ bạc, kích mọc tóc bên em là theo công thức của y học cổ truyền xưa\n\n" +
    "Nhà làm 100% từ hà thủ ô, bồ kết, bách diệp, sả, gừng, vỏ bưởi, chanh + thêm vài thảo dược quý bí quyết gia truyền điều trị bạc tăng melanin tóc tự nhiên, phục hồi nang tóc.\n\n" +
    "Cốt thảo dược cô đặc giúp kích thích nang tóc mọc nhanh, trị bạc tự nhiên chỉ sau 7 lần gội.",
  "Cốt thảo dược dầu gội phủ bạc, kích mọc tóc nhà em được nấu theo công thức y học cổ truyền xưa ạ\n\n" +
    "Thành phần nhà tự làm 100% từ hà thủ ô, bồ kết, bách diệp, sả, gừng, vỏ bưởi, chanh cùng vài vị thảo dược quý bí quyết gia truyền, giúp điều trị bạc, tăng melanin tóc tự nhiên và phục hồi nang tóc.\n\n" +
    "Chất cốt cô đặc thấm sâu giúp kích thích nang tóc mọc nhanh, cải thiện bạc tự nhiên chỉ sau 7 lần gội.",
  "Bên em làm dòng Cốt thảo dược dầu gội phủ bạc, kích mọc tóc chuẩn theo công thức y học cổ truyền xưa nè chị\n\n" +
    "100% thảo mộc nhà tự nấu gồm hà thủ ô, bồ kết, bách diệp, sả, gừng, vỏ bưởi, chanh và thêm vài vị thảo dược quý bí quyết gia truyền để trị bạc, tăng melanin tự nhiên và phục hồi nang tóc.\n\n" +
    "Vì là cốt thảo dược cô đặc nên giúp kích thích nang tóc mọc nhanh, trị bạc tự nhiên chỉ sau 7 lần gội.",
  "Dòng Cốt thảo dược dầu gội phủ bạc, kích mọc tóc bên em nấu theo đúng bài thuốc y học cổ truyền xưa đó chị\n\n" +
    "Nguyên liệu nhà làm 100% từ hà thủ ô, bồ kết, bách diệp, sả, gừng, vỏ bưởi, chanh kết hợp thêm vài thảo dược quý bí quyết gia truyền giúp phục hồi nang tóc, tăng melanin tự nhiên để trị bạc từ gốc.\n\n" +
    "Cốt thảo dược cô đặc hỗ trợ kích thích nang tóc mọc nhanh, phủ bạc tự nhiên chỉ sau 7 lần gội ạ.",
  "Đây là Cốt thảo dược dầu gội phủ bạc, kích mọc tóc bên em nấu theo công thức y học cổ truyền xưa chị nha\n\n" +
    "Nhà tự làm hoàn toàn 100% từ hà thủ ô, bồ kết, bách diệp, sả, gừng, vỏ bưởi, chanh cộng thêm vài thảo dược quý bí quyết gia truyền, giúp tăng melanin tóc tự nhiên, điều trị bạc và phục hồi nang tóc.\n\n" +
    "Nhờ dạng cốt cô đặc nên kích thích nang tóc mọc nhanh, trị bạc tự nhiên chỉ sau 7 lần gội luôn ạ.",
  "Cốt thảo dược dầu gội phủ bạc, kích mọc tóc nhà em nấu chuẩn theo công thức của y học cổ truyền xưa\n\n" +
    "100% tự nhiên từ hà thủ ô, bồ kết, bách diệp, sả, gừng, vỏ bưởi, chanh cùng vài thảo dược quý bí quyết gia truyền, tập trung phục hồi nang tóc, tăng melanin tóc tự nhiên và trị bạc.\n\n" +
    "Cốt thảo dược cô đặc giúp nang tóc mọc nhanh hơn và trị bạc tự nhiên chỉ sau 7 lần gội chị ạ.",
];

function pickRandomVariant(variants: string[]): string {
  const index = Math.floor(Math.random() * variants.length);
  return variants[index] || variants[0];
}
const sessions = new Map<string, SessionState>();
const handedOffUsers = new Map<string, number>();
const recentPitchReplies = new Map<string, { reply: ConsultantReply; at: number }>();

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
- Nguồn gốc & công thức: Theo công thức của y học cổ truyền xưa.
- Thành phần: Nhà làm 100% từ hà thủ ô, bồ kết, bách diệp, sả, gừng, vỏ bưởi, chanh cộng thêm vài thảo dược quý bí quyết gia truyền điều trị bạc, tăng melanin tóc tự nhiên, phục hồi nang tóc.
- Công dụng: Cốt thảo dược cô đặc giúp kích thích nang tóc mọc nhanh, trị bạc tự nhiên chỉ sau 7 lần gội.
- Câu chuyện thật để kể khi tư vấn: Mẹ em năm nay 71 tuổi rồi, dùng sau 7 ngày tóc đen trẻ ra nhiều lắm; bà làm ở y học cổ truyền nên chỉ cho em theo điều trị bên đó tốt lắm.
- KHÔNG tự ý bịa giá bán, dung tích, hay chương trình khuyến mãi nếu không có trong phần THÔNG TIN BỔ SUNG.

### KỊCH BẢN & ĐỊNH DẠNG TRẢ LỜI (KHÓA CHẶT ĐÚNG 2 BƯỚC - KHÔNG TƯ VẤN TỰ DO):
Bạn phải trả về JSON gồm đúng 2 trường:
- "intent": chỉ được chọn 1 trong 2 giá trị:
  1) "greeting": DÙNG CHO TIN NHẮN ĐẦU TIÊN khi khách chưa nêu tình trạng tóc (kể cả khi khách nhắn "Mua hàng", "Đặt hàng", "Tư vấn", "Giá bao nhiêu", "Chào shop", "Hi"). Chào thân thiện tự nhiên và hỏi thăm ngắn gọn xem khách đang bị bạc tóc, rụng tóc hay cả hai. TUYỆT ĐỐI KHÔNG hỏi "chị muốn lấy mấy chai" hay chốt đơn ở đây.
  2) "pitch": dùng khi khách nêu tình trạng tóc (bị bạc, bị rụng, bị cả 2, tóc thưa, hói, rụng sau sinh, bạc sớm...) HOẶC khi khách nhắn lượt thứ 2 sau khi bot đã chào hỏi thăm ở lượt 1.
- "text_1": ĐÚNG 1 câu nhắn ngắn tự nhiên (dưới 250 ký tự, phần giới thiệu công thức thảo dược & ảnh hệ thống tự ghép nối sau "text_1").

QUAN TRỌNG VỀ CÁCH DIỄN ĐẠT "text_1":
- Với intent="greeting": chào tự nhiên (biến tấu linh hoạt, không lặp một câu cứng) và hỏi thăm ngắn gọn xem khách đang bị bạc tóc, rụng tóc hay cả hai.
- Với intent="pitch":
  + Nếu khách CÓ nêu tình trạng tóc (bạc, rụng, cả 2...): BẮT BUỘC viết 1 câu trấn an theo đúng mẫu "Dạ mình đừng lo lắng quá ạ" (có thể biến tấu nhẹ tự nhiên như "Dạ chị đừng lo lắng quá nha", "Dạ bị rụng tóc nhiều thế này mình đừng lo lắng quá nha chị", "Dạ tóc bạc mình đừng lo lắng quá nha chị").
  + Nếu khách hỏi/nói việc khác mà KHÔNG nói tình trạng tóc (VD hỏi giá, hỏi cách dùng, muốn mua...): viết 1 câu dẫn tự nhiên ngắn gọn theo đúng ngữ cảnh khách vừa hỏi để mời khách xem bộ ảnh & thông tin thảo dược bên em (KHÔNG tự bịa giá nếu không có trong THÔNG TIN BỔ SUNG, KHÔNG hỏi mua mấy chai).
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
    intent: {
      type: Type.STRING,
      enum: ["greeting", "pitch"],
    },
    text_1: {
      type: Type.STRING,
    },
  },
  required: ["intent", "text_1"],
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
  for (const [key, entry] of recentPitchReplies.entries()) {
    if (now - entry.at > PITCH_GRACE_WINDOW_MS) {
      recentPitchReplies.delete(key);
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

function isHairConditionText(text: string): boolean {
  return /(?:rụng|bạc|thưa|hói|cả\s*2|cả\s*hai|bị\s*2|tóc\s*yếu|chẻ\s*ngọn)/i.test(text);
}

function isExistingCustomerFeedback(text: string): boolean {
  const trimmed = text.trim();
  if (/^[👍👌❤️🙏👏😊🥰😍]+$/u.test(trimmed)) {
    return true;
  }
  return /(?:đã nhận|nhận được|nhận hàng|đang gội|mới gội|gội rồi|dùng rồi|đã gội|đã dùng|hôm qua gội|đã mua|mua rồi|lần trước|hôm trước|giao rồi|ship rồi|feedback|cảm ơn em|cảm ơn shop)/i.test(
    trimmed
  );
}

const REASSURANCE_VARIANTS = [
  "Dạ mình đừng lo lắng quá ạ",
  "Dạ chị đừng lo lắng quá nha",
  "Dạ mình đừng lo lắng quá nha chị",
  "Dạ chị cứ yên tâm đừng lo lắng quá ạ",
];

function makeFallbackPitchText1(query: string): string {
  const lower = query.toLowerCase();
  if (lower.includes("rụng") && !lower.includes("bạc")) {
    return "Dạ bị rụng tóc nhiều thế này mình đừng lo lắng quá nha chị";
  }
  if (lower.includes("bạc") && !lower.includes("rụng")) {
    return "Dạ bị bạc tóc thì mình đừng lo lắng quá nha chị";
  }
  return pickRandomVariant(REASSURANCE_VARIANTS);
}

function normalizePitchText1(rawText1: string, query: string): string {
  const trimmed = rawText1.trim();
  // Nếu khách nêu tình trạng tóc -> luôn giữ đúng mẫu trấn an "Dạ mình đừng lo lắng quá..."
  if (isHairConditionText(query)) {
    if (trimmed && /(?:đừng lo|lo lắng)/i.test(trimmed)) {
      return trimmed;
    }
    return makeFallbackPitchText1(query);
  }
  // Nếu khách nói ý khác (VD hỏi giá, cách dùng...) -> giữ câu dẫn theo ngữ cảnh của AI
  if (trimmed) {
    return trimmed;
  }
  return "Dạ để em gửi chị xem bộ cốt thảo dược nhà em đang dùng trước nha chị.";
}

function buildPitchReply(
  text1: string,
  includeImages = true
): { reply: ConsultantReply; historySummary: string; pitchedThisTurn: boolean } {
  const cleanText1 = splitMessage(text1, MAX_BOTCAKE_TEXT_LENGTH)[0] || makeFallbackPitchText1("");
  const rawStory = pickRandomVariant(HERBAL_MOTHER_STORY_VARIANTS);
  const rawProduct = pickRandomVariant(HERBAL_PRODUCT_VARIANTS);
  const storyText = splitMessage(rawStory, MAX_BOTCAKE_TEXT_LENGTH)[0] || rawStory;
  const productText = splitMessage(rawProduct, MAX_BOTCAKE_TEXT_LENGTH)[0] || rawProduct;

  const steps: ReplyStep[] = [{ type: "text", text: cleanText1 }];
  const motherImageUrls: string[] = [];

  if (includeImages) {
    // Lưu giữ thứ tự slot: [0]=before-after (img_1), [1]=cot_thao_duoc (img_2), [2]=before-after_2 (img_3)
    for (const url of config.r2MotherImages) {
      motherImageUrls.push(url);
    }
    // Trên Messenger gửi before-after (img_1, img_3) trước, rồi mới tới text_2 -> text_3 -> cot_thao_duoc (img_2)
    if (motherImageUrls[0]) {
      steps.push({ type: "image", url: motherImageUrls[0] });
    }
    if (motherImageUrls[2]) {
      steps.push({ type: "image", url: motherImageUrls[2] });
    }
  }

  steps.push({ type: "text", text: storyText });
  steps.push({ type: "text", text: productText });

  if (includeImages && motherImageUrls[1]) {
    steps.push({ type: "image", url: motherImageUrls[1] });
  }

  const textMessages = [cleanText1, storyText, productText];
  const historySummary = [
    cleanText1,
    includeImages && motherImageUrls.length > 0 ? "[Đã gửi bộ ảnh trước/sau & cốt thảo dược]" : "",
    storyText,
    productText,
  ]
    .filter(Boolean)
    .join("\n");

  return {
    reply: {
      steps,
      textMessages,
      imageUrls: [...motherImageUrls],
      motherImageUrls,
      feedbackImageUrls: [],
      combinedText: textMessages.join("\n\n"),
      handedOff: false,
    },
    historySummary,
    pitchedThisTurn: includeImages,
  };
}

function parseAiOutput(
  rawOutput: string,
  query: string,
  forceTurn1Greeting = false
): { reply: ConsultantReply; historySummary: string; pitchedThisTurn: boolean } {
  const trimmed = rawOutput.trim();
  let parsed: AiFastResponse | null = null;
  try {
    parsed = JSON.parse(trimmed) as AiFastResponse;
  } catch {
    parsed = null;
  }

  const text1 = (parsed?.text_1 ?? "").trim();

  if (forceTurn1Greeting) {
    const greetingText =
      parsed?.intent === "greeting" && text1
        ? text1
        : "Dạ em chào chị ạ, không biết tóc mình đang bị bạc nhiều hay rụng nhiều ạ để em tư vấn cho mình nha.";
    const reply = makeTextOnlyReply(greetingText);
    return {
      reply,
      historySummary: reply.combinedText,
      pitchedThisTurn: false,
    };
  }

  // Khóa chết tư vấn tự do: mọi trường hợp còn lại (đã nêu tình trạng hoặc lượt 2) đều đi theo form pitch + ảnh mother
  return buildPitchReply(normalizePitchText1(text1, query), true);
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

function makeNoopReply(): ConsultantReply {
  return {
    steps: [],
    textMessages: [],
    imageUrls: [],
    motherImageUrls: [],
    feedbackImageUrls: [],
    combinedText: "",
    handedOff: false,
  };
}

function makePitchGraceReply(cached: ConsultantReply): ConsultantReply {
  return {
    steps: [],
    textMessages: ["", cached.textMessages[1] || "", cached.textMessages[2] || ""],
    imageUrls: [...cached.imageUrls],
    motherImageUrls: [...cached.motherImageUrls],
    feedbackImageUrls: [...cached.feedbackImageUrls],
    combinedText: "",
    handedOff: true,
  };
}

function markPitchCompleted(sessionId: string | undefined, reply: ConsultantReply): void {
  if (!sessionId) {
    return;
  }
  const now = Date.now();
  handedOffUsers.set(sessionId, now);
  recentPitchReplies.set(sessionId, { reply, at: now });
  sessions.delete(sessionId);
  reply.handedOff = true;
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

  // Nếu khách đã hoàn tất luồng tự động / đã bị ngắt trước đó -> im lặng hoàn toàn, không gọi Gemini nữa
  if (isSessionHandedOff(normalizedSessionId)) {
    const recentPitch = normalizedSessionId ? recentPitchReplies.get(normalizedSessionId) : undefined;
    if (recentPitch && Date.now() - recentPitch.at <= PITCH_GRACE_WINDOW_MS) {
      console.log(`⏳ [PitchGrace] Khách ${normalizedSessionId} nhắn liên tiếp trong ${PITCH_GRACE_WINDOW_MS / 1000}s -> giữ nguyên biến ảnh/text_2 cho luồng 1, đặt has_text_1=no.`);
      return makePitchGraceReply(recentPitch.reply);
    }
    console.log(`🔇 [Handoff] Khách ${normalizedSessionId} đã ngắt bot trước đó -> bỏ qua không gọi AI.`);
    return makeSilentHandoffReply();
  }

  // Nếu Botcake gửi URL ảnh/tệp đính kèm (do khách chỉ gửi ảnh không kèm chữ) -> không đọc nhầm số trong URL
  const isImageOnly = /^https?:\/\/\S+$/i.test(query.trim());
  const effectiveQuery = isImageOnly ? "Khách vừa gửi ảnh tình trạng tóc" : query;

  const sessionState = getSessionState(normalizedSessionId);
  const history = sessionState?.history ?? [];
  const alreadyPitched = Boolean(sessionState?.pitched);

  // Khách đã được chào hỏi rồi mới gửi ảnh: KHÔNG coi ảnh là lượt 2 để bắn bài giới thiệu.
  // Thường khách gửi ảnh rồi nhắn chữ ("Chị bị thưa tóc") ngay sau đó; nếu ảnh kích hoạt bài giới thiệu
  // thì tin chữ đến sau sẽ ghi đè biến Botcake (text_1 rỗng) làm luồng đầu bị đứt, khách không nhận được gì.
  // Bỏ qua ảnh (không đổi trạng thái), để tin chữ kế tiếp chạy luồng bình thường.
  if (isImageOnly && history.length > 0 && !alreadyPitched) {
    console.log(`🖼️  [ImageSkip] Khách ${normalizedSessionId || "external"} gửi ảnh sau lời chào -> chờ tin chữ kế tiếp, không chạy luồng.`);
    return makeNoopReply();
  }

  // Khách cũ quay lại gửi feedback / cảm ơn / 👍 -> im lặng luôn để nhân viên tiếp, không giới thiệu lại
  if (history.length === 0 && isExistingCustomerFeedback(effectiveQuery)) {
    if (normalizedSessionId) {
      handedOffUsers.set(normalizedSessionId, Date.now());
      sessions.delete(normalizedSessionId);
    }
    console.log(`💬 [FeedbackGuard] Khách cũ ${normalizedSessionId || "external"} gửi feedback ("${effectiveQuery}") -> im lặng.`);
    return makeSilentHandoffReply();
  }

  // Nếu đã qua bước giới thiệu sản phẩm -> khóa chết hoàn toàn, không tư vấn AI tự do nữa
  if (alreadyPitched) {
    if (normalizedSessionId) {
      handedOffUsers.set(normalizedSessionId, Date.now());
      sessions.delete(normalizedSessionId);
    }
    console.log(`🔒 [StrictLock] Khách ${normalizedSessionId || "external"} đã qua bước giới thiệu -> im lặng.`);
    return makeSilentHandoffReply();
  }

  const client = getAIClient();
  if (!client) {
    return makeTextOnlyReply(
      "⚠️ Hệ thống tư vấn chưa được kích hoạt (chưa cấu hình GEMINI_API_KEY).\n" +
        "Vui lòng liên hệ quản trị viên để cập nhật API Key nhé!"
    );
  }

  const hasCondition = isHairConditionText(effectiveQuery);
  const forceTurn1Greeting = history.length === 0 && !hasCondition;

  const userTurnText = forceTurn1Greeting
    ? `${effectiveQuery}\n\n[Ghi chú hệ thống: Đây là TIN NHẮN ĐẦU TIÊN và khách chưa nói rõ tình trạng tóc. BẮT BUỘC chọn intent="greeting", chào tự nhiên và hỏi khách đang bị bạc tóc hay rụng nhiều; KHÔNG hỏi mua mấy chai.]`
    : hasCondition
      ? `${effectiveQuery}\n\n[Ghi chú hệ thống: Khách đã nêu tình trạng tóc. BẮT BUỘC chọn intent="pitch" và viết "text_1" theo đúng mẫu trấn an "Dạ mình đừng lo lắng quá ạ".]`
      : `${effectiveQuery}\n\n[Ghi chú hệ thống: Khách nói ý khác ở lượt 2 mà không nêu tình trạng tóc. BẮT BUỘC chọn intent="pitch", viết 1 câu dẫn ngắn gọn theo đúng ngữ cảnh khách vừa hỏi để mời khách xem bộ thảo dược bên dưới (KHÔNG tự bịa giá nếu không có trong THÔNG TIN BỔ SUNG, KHÔNG hỏi mua mấy chai).]`;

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
          maxOutputTokens: 220,
          abortSignal: AbortSignal.timeout(GEMINI_TIMEOUT_MS),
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

      const { reply, historySummary, pitchedThisTurn } = parseAiOutput(
        rawText,
        effectiveQuery,
        forceTurn1Greeting
      );
      if (reply.steps.length === 0) {
        return makeTextOnlyReply("Dạ chị cho em hỏi mình đang gặp tình trạng bạc tóc hay rụng nhiều ạ?");
      }

      console.log(`🤖 [AI] Model: ${modelName} | ${Date.now() - startedAt}ms | steps=${reply.steps.length}`);
      appendSessionHistory(normalizedSessionId, effectiveQuery, historySummary || reply.combinedText, pitchedThisTurn);

      if (pitchedThisTurn && normalizedSessionId) {
        markPitchCompleted(normalizedSessionId, reply);
        console.log(`🛑 [StopAfterPitch] Khách ${normalizedSessionId} đã nhận đủ bài giới thiệu -> tự ngắt bot để nhân viên tư vấn.`);
      }

      return reply;
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : String(error);
      const isTimeout = error instanceof Error && (error.name === "TimeoutError" || error.name === "AbortError" || msg.includes("timed out") || msg.includes("aborted"));
      const isTransient =
        isTimeout ||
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

      if (!forceTurn1Greeting && isTransient) {
        console.warn(`⚡ [FastPitchFallback] Model "${modelName}" chậm/lỗi (${Date.now() - startedAt}ms) -> trả ngay kịch bản tư vấn để tránh Botcake timeout.`);
        const fallback = buildPitchReply(normalizePitchText1("", effectiveQuery), true);
        markPitchCompleted(normalizedSessionId, fallback.reply);
        return fallback.reply;
      }

      if (shouldFallback && idx < candidateModels.length - 1 && !isTimeout) {
        console.warn(`⚠️ [Gemini Fallback] Model "${modelName}" lỗi sau ${Date.now() - startedAt}ms (${msg.slice(0, 160)}), chuyển nhanh sang model dự phòng...`);
        continue;
      }

      console.error("❌ [Gemini Error]:", error);

      if (msg.includes("API_KEY_INVALID") || msg.includes("401")) {
        return makeTextOnlyReply("⚠️ GEMINI_API_KEY không hợp lệ hoặc đã hết hạn. Vui lòng kiểm tra lại cấu hình trên máy chủ!");
      }

      if (history.length === 0) {
        const greetingReply = makeTextOnlyReply("Dạ em chào chị, mình đang gặp vấn đề bạc tóc hay rụng nhiều ạ để em tư vấn kỹ hơn cho mình nha?");
        appendSessionHistory(normalizedSessionId, effectiveQuery, greetingReply.combinedText, false);
        return greetingReply;
      }

      if (msg.includes("RESOURCE_EXHAUSTED") || msg.includes("429")) {
        return makeTextOnlyReply("Dạ hiện tin nhắn bên em đang hơi đông, chị đợi giúp em 1-2 phút rồi nhắn lại nhé ạ!");
      }

      return makeTextOnlyReply("Dạ mạng bên em đang hơi chập chờn chút, chị nhắn lại giúp em sau ít phút nhé ạ!");
    }
  }

  return makeTextOnlyReply("Dạ mạng bên em đang hơi chập chờn chút, chị nhắn lại giúp em sau ít phút nhé ạ!");
}

