import crypto from "crypto";
import express, { Request, Response } from "express";
import { config, validateConfig } from "./config";
import { askHairConsultant } from "./ai";
import { splitMessage } from "./services/messengerService";
import { handleMessagingEvent, WebhookMessagingEvent } from "./handlers/messageHandler";

interface RawBodyRequest extends Request {
  rawBody?: Buffer;
}

const MAX_STAGGER_WAIT_MS = 1200;
let nextAvailableReplySlotAt = 0;

async function waitForReplyPacing(): Promise<void> {
  if (config.botPaused || config.requestGapMs <= 0) {
    return;
  }
  const now = Date.now();
  const maxScheduledAt = now + MAX_STAGGER_WAIT_MS;
  const scheduledAt = Math.min(Math.max(now, nextAvailableReplySlotAt), maxScheduledAt);
  const waitMs = Math.max(0, scheduledAt - now);
  nextAvailableReplySlotAt = scheduledAt + config.requestGapMs;
  if (waitMs > 0) {
    await new Promise((resolve) => setTimeout(resolve, waitMs));
  }
}

const sessionTails = new Map<string, Promise<void>>();
const lastReplyAtBySession = new Map<string, number>();
const LAST_REPLY_RETENTION_MS = 5 * 60 * 1000;

/**
 * Xử lý tuần tự các request của CÙNG 1 khách và giãn cách phản hồi >= config.flowSpacingMs.
 * Botcake lưu kết quả API vào biến chung của khách rồi chờ Smart Delay mới kiểm tra has_text_1;
 * nếu 2 phản hồi đến sát nhau thì luồng sau ghi đè biến của luồng trước (gây lặp tin hoặc đứt luồng).
 */
async function runSpacedPerSession<T>(sessionId: string, task: () => Promise<T>): Promise<T> {
  if (sessionId === "external" || config.flowSpacingMs <= 0) {
    return task();
  }

  const previousTail = sessionTails.get(sessionId) ?? Promise.resolve();
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const myTail = previousTail.then(() => gate);
  sessionTails.set(sessionId, myTail);

  await previousTail;
  try {
    const result = await task();

    const lastAt = lastReplyAtBySession.get(sessionId);
    if (lastAt !== undefined) {
      const waitMs = lastAt + config.flowSpacingMs - Date.now();
      if (waitMs > 0) {
        console.log(`⏱️  [FlowSpacing] Khách ${sessionId}: giữ phản hồi thêm ${waitMs}ms để không ghi đè biến của luồng Botcake trước.`);
        await new Promise((resolve) => setTimeout(resolve, waitMs));
      }
    }
    const now = Date.now();
    lastReplyAtBySession.set(sessionId, now);
    for (const [key, at] of lastReplyAtBySession.entries()) {
      if (now - at > LAST_REPLY_RETENTION_MS) {
        lastReplyAtBySession.delete(key);
      }
    }
    return result;
  } finally {
    release();
    if (sessionTails.get(sessionId) === myTail) {
      sessionTails.delete(sessionId);
    }
  }
}

interface WebhookBody {
  object?: string;
  entry?: Array<{
    id?: string;
    time?: number;
    messaging?: WebhookMessagingEvent[];
  }>;
}

/**
 * Xác thực chữ ký X-Hub-Signature-256 từ Meta bằng FB_APP_SECRET
 */
function verifyMetaSignature(rawBody: Buffer | undefined, signatureHeader: string | undefined): boolean {
  if (!config.fbAppSecret || config.fbAppSecret === "your_app_secret_here") {
    return true;
  }
  if (!rawBody || !signatureHeader || !signatureHeader.startsWith("sha256=")) {
    return false;
  }

  const expectedHash = crypto
    .createHmac("sha256", config.fbAppSecret)
    .update(rawBody)
    .digest("hex");
  const expectedSignature = `sha256=${expectedHash}`;

  const expectedBuf = Buffer.from(expectedSignature, "utf8");
  const receivedBuf = Buffer.from(signatureHeader, "utf8");

  if (expectedBuf.length !== receivedBuf.length) {
    return false;
  }

  return crypto.timingSafeEqual(expectedBuf, receivedBuf);
}

export function createApp(): express.Express {
  const app = express();

  // Lưu rawBody để verify chữ ký X-Hub-Signature-256
  app.use(
    express.json({
      verify: (req, _res, buf) => {
        (req as RawBodyRequest).rawBody = buf;
      },
    })
  );

  // Healthcheck cho Railway
  app.get("/", (_req: Request, res: Response) => {
    res.status(200).json({
      status: "ok",
      bot: config.botName,
      timestamp: new Date().toISOString(),
    });
  });

  // Meta Webhook Verification
  app.get("/webhook", (req: Request, res: Response) => {
    const mode = req.query["hub.mode"];
    const token = req.query["hub.verify_token"];
    const challenge = req.query["hub.challenge"];

    if (mode === "subscribe" && config.fbVerifyToken && token === config.fbVerifyToken) {
      console.log("✅ [Webhook] Xác minh Meta Webhook thành công!");
      res.status(200).send(typeof challenge === "string" ? challenge : "");
      return;
    }

    console.warn("⚠️  [Webhook] Xác minh Meta Webhook thất bại (verify_token không khớp).");
    res.sendStatus(403);
  });

  // Nhận sự kiện từ Meta Messenger Webhook
  app.post("/webhook", (req: RawBodyRequest, res: Response) => {
    const signature = req.header("x-hub-signature-256");
    if (!verifyMetaSignature(req.rawBody, signature)) {
      console.warn("🔒 [Webhook] Chữ ký X-Hub-Signature-256 không hợp lệ, từ chối request.");
      res.sendStatus(403);
      return;
    }

    const body = req.body as WebhookBody;
    if (body?.object !== "page") {
      res.sendStatus(404);
      return;
    }

    // Trả về 200 OK ngay lập tức để tránh Meta timeout & retry
    res.status(200).send("EVENT_RECEIVED");

    // Xử lý bất đồng bộ các messaging events
    const entries = Array.isArray(body.entry) ? body.entry : [];
    for (const entry of entries) {
      const messagingEvents = Array.isArray(entry.messaging) ? entry.messaging : [];
      for (const event of messagingEvents) {
        void handleMessagingEvent(event).catch((err) => {
          console.error("❌ [Webhook] Lỗi bất đồng bộ khi xử lý event:", err);
        });
      }
    }
  });

  // API trực tiếp cho Botcake / Fchat / ManyChat (HTTP Request)
  app.post("/api/reply", async (req: Request, res: Response) => {
    try {
      const body = (req.body || {}) as Record<string, unknown>;
      const rawInput = body.message ?? body.text ?? body.query ?? body.content ?? "";
      const userMessage = typeof rawInput === "string" ? rawInput.trim() : "";

      if (!userMessage) {
        res.status(400).json({ error: "Missing 'message' in JSON body" });
        return;
      }

      const rawSender = body.sender_id ?? body.user_id ?? body.psid ?? body.contact_id ?? "external";
      const senderId =
        typeof rawSender === "string" || typeof rawSender === "number" ? String(rawSender).trim() || "external" : "external";
      console.log(`🌐 [/api/reply] Từ: ${senderId} | Nội dung: "${userMessage}"`);

      // Tin chỉ chứa link ảnh/tệp đính kèm: bỏ qua hoàn toàn, trả 204 (không có nội dung) để Botcake
      // không lưu gì vào biến của khách -> không ghi đè biến của luồng bài giới thiệu đang chạy cùng lúc.
      if (/^https?:\/\/\S+$/i.test(userMessage)) {
        console.log(`🖼️  [ImageIgnore] Khách ${senderId} gửi ảnh/tệp -> bỏ qua hoàn toàn (HTTP 204).`);
        res.status(204).end();
        return;
      }

      await waitForReplyPacing();
      const result = await runSpacedPerSession(senderId, () => askHairConsultant(userMessage, senderId));
      const chunks = splitMessage(result.combinedText, 1100);
      const reply = chunks[0] || result.combinedText.slice(0, 1100);

      if (req.query.format === "dynamic") {
        res.status(200).json({
          version: "v2",
          content: {
            messages: result.steps,
          },
        });
        return;
      }

      res.status(200).json({
        reply,
        chunks,
        texts: result.textMessages,
        images: result.imageUrls,
        text_1: result.textMessages[0] || "",
        text_2: result.textMessages[1] || "",
        text_3: result.textMessages[2] || "",
        mother_image_1: result.motherImageUrls[0] || "",
        mother_image_2: result.motherImageUrls[1] || "",
        mother_image_3: result.motherImageUrls[2] || "",
        feedback_image_1: result.feedbackImageUrls[0] || "",
        image_1: result.imageUrls[0] || "",
        image_2: result.imageUrls[1] || "",
        image_3: result.imageUrls[2] || "",
        image_4: result.imageUrls[3] || "",
        handed_off: result.handedOff,
        stop_bot: result.handedOff ? "true" : "false",
        has_text_1: result.textMessages[0] ? "yes" : "no",
        has_mother_images: result.motherImageUrls.length > 0 ? "yes" : "no",
        has_text_2: result.textMessages[1] ? "yes" : "no",
        has_text_3: result.textMessages[2] ? "yes" : "no",
        has_feedback: result.feedbackImageUrls.length > 0 ? "yes" : "no",
        messages: result.steps,
      });
    } catch (error) {
      console.error("❌ [/api/reply] Lỗi xử lý:", error);
      res.status(500).json({ error: "Internal server error" });
    }
  });

  return app;
}

if (require.main === module) {
  console.log("===================================================");
  console.log(`💇 KHỞI ĐỘNG ${config.botName.toUpperCase()} (MESSENGER) 💇`);
  console.log("===================================================\n");

  validateConfig();

  const app = createApp();
  app.listen(config.port, "0.0.0.0", () => {
    console.log(`🚀 [Server] Đang lắng nghe tại http://0.0.0.0:${config.port}`);
    console.log(`🔗 [Webhook] Endpoint: /webhook | Healthcheck: /`);
  });
}

