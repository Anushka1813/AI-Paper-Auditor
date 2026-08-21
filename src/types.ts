export interface PaperInput {
  paperText?: string;
  pdfBase64?: string;
  pdfFileName?: string;
  pdfFileSize?: string;
  paperTitle?: string;
  arxivId?: string;
  focusArea?: string;
}

export interface SamplePaper {
  id: string;
  title: string;
  authors: string;
  venue: string;
  year: number;
  arxivId?: string;
  category: "LLM & Attention" | "Fine-Tuning & Efficiency" | "Computer Vision & Multimodal" | "Generative & Diffusion" | "Alignment & RL";
  summary: string;
  keyNovelty: string;
  precomputedAudit?: string;
}

export interface ArXivMetadata {
  id: string;
  title: string;
  summary: string;
  published: string;
  authors: string[];
  pdfUrl: string;
  arxivUrl: string;
}

export interface QAHistoryItem {
  id: string;
  question: string;
  answer: string;
  timestamp: string;
}

export interface ChatMessage {
  id: string;
  question?: string;
  answer?: string;
  timestamp?: string;
}

export interface ParsedAuditSections {
  raw: string;
  section1?: {
    title: string;
    content: string;
    problem?: string;
    novelty?: string;
  };
  section2?: {
    title: string;
    content: string;
    framework?: string;
    mathFormulations?: string;
    implementationDetails?: string;
  };
  section3?: {
    title: string;
    content: string;
    datasets?: string;
    preprocessing?: string;
  };
  section4?: {
    title: string;
    content: string;
    tableMarkdown?: string;
  };
  section5?: {
    title: string;
    content: string;
    computationalOverheads?: string;
    engineeringTranslation?: string;
  };
}
