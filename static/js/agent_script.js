let currentChatId = 'chat-0';
let abortController = null;
let MAX_MODEL_LEN = 64000;

async function initModelInfo() {
    try {
        const response = await fetch('/api/chat/model-info');
        const data = await response.json();
        if (data.success && data.data?.max_context_length) {
            MAX_MODEL_LEN = data.data.max_context_length;
            updateTokenProgress(0, MAX_MODEL_LEN);
        }
    } catch (e) {
        console.log('获取模型信息失败，使用默认值');
    }
}

document.addEventListener('DOMContentLoaded', initModelInfo);

function formatTokens(num) {
    if (num >= 1000) {
        return (num / 1000).toFixed(num >= 10000 ? 0 : 1) + 'K';
    }
    return num.toString();
}

function updateTokenProgress(used, total = MAX_MODEL_LEN) {
    const progress = document.getElementById('tokenProgress');
    const text = document.getElementById('tokenText');

    const percent = Math.min((used / total) * 100, 100);
    progress.style.width = `${percent}%`;

    progress.className = 'token-progress';
    if (percent < 70) {
        progress.classList.add('green');
    } else if (percent < 85) {
        progress.classList.add('yellow');
    } else {
        progress.classList.add('red');
    }

    text.textContent = `${formatTokens(used)} / ${formatTokens(total)} tokens (${percent.toFixed(1)}%)`;
}

function toggleTheme() {
    document.body.classList.toggle('cyber');
    const isCyber = document.body.classList.contains('cyber');
    const btn = document.querySelector('.cyber-toggle');
    btn.textContent = isCyber ? '浅色模式' : '暗夜模式';
    localStorage.setItem('agent-theme', isCyber ? 'cyber' : 'default');
}

(function initTheme() {
    const saved = localStorage.getItem('agent-theme');
    if (saved === 'cyber') {
        document.body.classList.add('cyber');
        document.querySelector('.cyber-toggle').textContent = '浅色模式';
    }
})();

function toggleSidebar() {
    document.getElementById('sidebar').classList.toggle('collapsed');
}

(function initResizers() {
    const verticalResizer = document.getElementById('verticalResizer');
    const horizontalResizer = document.getElementById('horizontalResizer');
    const sidebar = document.getElementById('sidebar');
    const mainContent = document.querySelector('.main-content');
    const chatContainer = document.getElementById('chatContainer');
    const inputArea = document.querySelector('.input-area');

    let isVerticalDragging = false;
    let isHorizontalDragging = false;
    let startX = 0;
    let startY = 0;
    let startWidth = 0;
    let startHeight = 0;
    let startInputHeight = 0;

    verticalResizer.addEventListener('mousedown', function (e) {
        isVerticalDragging = true;
        verticalResizer.classList.add('dragging');
        startX = e.clientX;
        startWidth = sidebar.offsetWidth;
        document.body.style.cursor = 'col-resize';
        e.preventDefault();
    });

    horizontalResizer.addEventListener('mousedown', function (e) {
        isHorizontalDragging = true;
        horizontalResizer.classList.add('dragging');
        startY = e.clientY;
        startHeight = chatContainer.offsetHeight;
        startInputHeight = inputArea.offsetHeight;
        chatContainer.style.flex = 'none';
        inputArea.style.flex = 'none';
        document.body.style.cursor = 'row-resize';
        e.preventDefault();
    });

    document.addEventListener('mousemove', function (e) {
        if (isVerticalDragging) {
            const deltaX = e.clientX - startX;
            const newWidth = startWidth + deltaX;
            const minWidth = 180;
            const maxWidth = window.innerWidth * 0.6;

            if (newWidth >= minWidth && newWidth <= maxWidth) {
                sidebar.style.width = newWidth + 'px';
            }
        } else if (isHorizontalDragging) {
            const deltaY = startY - e.clientY;
            const newInputHeight = startInputHeight + deltaY;
            const newChatHeight = startHeight - deltaY;

            const minChatHeight = 100;
            const minInputHeight = 80;
            const mainContentHeight = mainContent.offsetHeight;
            const headerHeight = document.querySelector('.header')?.offsetHeight || 60;
            const resizerHeight = 4;
            const maxChatHeight = mainContentHeight - headerHeight - minInputHeight - resizerHeight;
            const maxInputHeight = mainContentHeight - headerHeight - minChatHeight - resizerHeight;

            if (newChatHeight >= minChatHeight && newChatHeight <= maxChatHeight &&
                newInputHeight >= minInputHeight && newInputHeight <= maxInputHeight) {
                chatContainer.style.height = newChatHeight + 'px';
                inputArea.style.height = newInputHeight + 'px';
            }
        }
    });

    document.addEventListener('mouseup', function () {
        if (isVerticalDragging) {
            isVerticalDragging = false;
            verticalResizer.classList.remove('dragging');
            document.body.style.cursor = '';
        }
        if (isHorizontalDragging) {
            isHorizontalDragging = false;
            horizontalResizer.classList.remove('dragging');
            document.body.style.cursor = '';
        }
    });
})();

document.addEventListener('click', function (e) {
    const menu = document.getElementById('uploadMenu');
    const btn = document.getElementById('plusBtn');
    if (!btn.contains(e.target) && !menu.contains(e.target)) {
        menu.classList.remove('show');
    }
});

function toggleUploadMenu() {
    document.getElementById('uploadMenu').classList.toggle('show');
}

function selectFile(type) {
    document.getElementById(type + 'File').click();
    document.getElementById('uploadMenu').classList.remove('show');
}

let positiveFiles = [];
let detectFiles = [];

const MAX_POSITIVE_IMAGES = 10;
const MAX_DETECT_IMAGES = 10;
const MAX_VIDEOS = 1;

function handleFileSelect(type, fileList) {
    const files = Array.from(fileList);
    
    if (type === 'positive') {
        const images = files.filter(f => f.type.startsWith('image/'));
        const videos = files.filter(f => f.type.startsWith('video/'));
        
        if (videos.length > 0) {
            alert('正样本只允许上传图片，不允许上传视频');
            positiveFiles = [];
            document.getElementById('positiveFile').value = '';
            updateUploadHint();
            document.getElementById('uploadMenu').classList.remove('show');
            return;
        }
        
        if (images.length > MAX_POSITIVE_IMAGES) {
            alert(`正样本图片最多上传${MAX_POSITIVE_IMAGES}张，您选择了${images.length}张，请重新选择`);
            positiveFiles = [];
            document.getElementById('positiveFile').value = '';
            updateUploadHint();
            document.getElementById('uploadMenu').classList.remove('show');
            return;
        }
        
        positiveFiles = [...images];
    } else {
        const images = files.filter(f => f.type.startsWith('image/'));
        const videos = files.filter(f => f.type.startsWith('video/'));
        
        if (images.length > 0 && videos.length > 0) {
            alert('待检测样本不能同时上传图片和视频，请重新选择');
            detectFiles = [];
            document.getElementById('detectFile').value = '';
            updateUploadHint();
            document.getElementById('uploadMenu').classList.remove('show');
            return;
        }
        
        if (images.length > MAX_DETECT_IMAGES) {
            alert(`待检测样本图片最多上传${MAX_DETECT_IMAGES}张，您选择了${images.length}张，请重新选择`);
            detectFiles = [];
            document.getElementById('detectFile').value = '';
            updateUploadHint();
            document.getElementById('uploadMenu').classList.remove('show');
            return;
        }
        
        if (videos.length > MAX_VIDEOS) {
            alert(`待检测样本视频最多上传${MAX_VIDEOS}个，您选择了${videos.length}个，请重新选择`);
            detectFiles = [];
            document.getElementById('detectFile').value = '';
            updateUploadHint();
            document.getElementById('uploadMenu').classList.remove('show');
            return;
        }
        
        detectFiles = [...images, ...videos];
    }
    updateUploadHint();
    document.getElementById('uploadMenu').classList.remove('show');
}

document.getElementById('positiveFile').addEventListener('change', function (e) {
    handleFileSelect('positive', e.target.files);
});

document.getElementById('detectFile').addEventListener('change', function (e) {
    handleFileSelect('detect', e.target.files);
});

function clearUploadFiles() {
    positiveFiles = [];
    detectFiles = [];
    document.getElementById('positiveFile').value = '';
    document.getElementById('detectFile').value = '';
    updateUploadHint();
}

function updateUploadHint() {
    const previewArea = document.getElementById('uploadPreviewArea');
    const previewContent = document.getElementById('uploadPreviewContent');
    const positiveCount = positiveFiles.length;
    const detectCount = detectFiles.length;

    if (positiveCount > 0 || detectCount > 0) {
        previewArea.style.display = 'block';
        
        let previewHtml = '';
        
        positiveFiles.forEach((file, index) => {
            const url = URL.createObjectURL(file);
            const fileType = file.type.split('/')[0];
            if (fileType === 'video') {
                previewHtml += `<div class="upload-preview-item" title="正样本: ${file.name}">
                    <video src="${url}" controls preload="metadata" class="upload-preview-video" />
                    <button class="upload-remove-btn" onclick="removeUploadFile('positive', ${index})" title="删除">✕</button>
                </div>`;
            } else {
                previewHtml += `<div class="upload-preview-item" title="正样本: ${file.name}">
                    <img src="${url}" alt="${file.name}" class="clickable-image" onclick="openLightbox('${url}')" />
                    <button class="upload-remove-btn" onclick="removeUploadFile('positive', ${index})" title="删除">✕</button>
                </div>`;
            }
        });
        
        detectFiles.forEach((file, index) => {
            const url = URL.createObjectURL(file);
            const fileType = file.type.split('/')[0];
            if (fileType === 'video') {
                previewHtml += `<div class="upload-preview-item" title="待检测: ${file.name}">
                    <video src="${url}" controls preload="metadata" class="upload-preview-video" />
                    <button class="upload-remove-btn" onclick="removeUploadFile('detect', ${index})" title="删除">✕</button>
                </div>`;
            } else {
                previewHtml += `<div class="upload-preview-item" title="待检测: ${file.name}">
                    <img src="${url}" alt="${file.name}" class="clickable-image" onclick="openLightbox('${url}')" />
                    <button class="upload-remove-btn" onclick="removeUploadFile('detect', ${index})" title="删除">✕</button>
                </div>`;
            }
        });
        
        previewContent.innerHTML = previewHtml;
    } else {
        previewArea.style.display = 'none';
        previewContent.innerHTML = '';
    }
}

function removeUploadFile(type, index) {
    if (type === 'positive') {
        positiveFiles.splice(index, 1);
    } else if (type === 'detect') {
        detectFiles.splice(index, 1);
    }
    updateUploadHint();
}

let isSending = false;
const timestamp = String(Math.floor(Date.now() / 1000));

marked.setOptions({ breaks: true, gfm: true });

function decodeHtmlEntities(text) {
    const entities = {
        '&amp;': '&',
        '&lt;': '<',
        '&gt;': '>',
        '&quot;': '"',
        '&#39;': "'",
        '&nbsp;': ' '
    };
    return text.replace(/&[#a-zA-Z0-9]+;/g, (match) => entities[match] || match);
}

function renderMarkdown(text) {
    let cleanText = text;
    cleanText = cleanText.replace(/```json\s*\{[\s\S]*?\}\s*```/g, '');
    cleanText = cleanText.replace(/```json\s*\[\s*\{[\s\S]*?\}\s*\]\s*```/g, '');

    cleanText = decodeHtmlEntities(cleanText);

    const formulaPlaceholders = [];
    let placeholderIndex = 0;

    cleanText = cleanText.replace(/\$\$([\s\S]+?)\$\$/g, (match, formula) => {
        const placeholder = `<!--FORMULA_BLOCK_${placeholderIndex}-->`;
        formulaPlaceholders.push({ type: 'block', formula: formula.trim() });
        placeholderIndex++;
        return placeholder;
    });

    cleanText = cleanText.replace(/\$([^\n$]+?)\$/g, (match, formula) => {
        const placeholder = `<!--FORMULA_INLINE_${placeholderIndex}-->`;
        formulaPlaceholders.push({ type: 'inline', formula: formula.trim() });
        placeholderIndex++;
        return placeholder;
    });

    let html = marked.parse(cleanText);

    html = html.replace(/<math[^>]*>[\s\S]*?<\/math>/g, (mathml) => {
        const latex = mathmlToLatex(mathml);
        if (latex) {
            try {
                return katex.renderToString(latex, { displayMode: true, throwOnError: false });
            } catch (e) {
                return `<code>${latex}</code>`;
            }
        }
        return mathml;
    });

    html = html.replace(/<!--FORMULA_BLOCK_(\d+)-->/g, (match, index) => {
        const formulaData = formulaPlaceholders[parseInt(index)];
        if (formulaData) {
            try {
                return katex.renderToString(formulaData.formula, { displayMode: true, throwOnError: false });
            } catch (e) {
                return `<code>$$${formulaData.formula}$$</code>`;
            }
        }
        return match;
    });

    html = html.replace(/<!--FORMULA_INLINE_(\d+)-->/g, (match, index) => {
        const formulaData = formulaPlaceholders[parseInt(index)];
        if (formulaData) {
            try {
                return katex.renderToString(formulaData.formula, { displayMode: false, throwOnError: false });
            } catch (e) {
                return `<code>$${formulaData.formula}$</code>`;
            }
        }
        return match;
    });

    return html;
}

function mathmlToLatex(mathml) {
    try {
        const tempDiv = document.createElement('div');
        tempDiv.innerHTML = mathml;
        const mathEl = tempDiv.querySelector('math');
        
        if (!mathEl) return null;

        let latex = '';
        const processNode = (node) => {
            if (node.nodeType === Node.TEXT_NODE) {
                latex += node.textContent;
                return;
            }
            
            const tag = node.tagName.toLowerCase();
            
            switch (tag) {
                case 'mi':
                    latex += node.textContent;
                    break;
                case 'mo':
                    latex += node.textContent;
                    break;
                case 'mn':
                    latex += node.textContent;
                    break;
                case 'msup':
                    const base = node.firstElementChild;
                    const exp = node.lastElementChild;
                    if (base && exp) {
                        processNode(base);
                        latex += '^{';
                        processNode(exp);
                        latex += '}';
                    }
                    break;
                case 'msub':
                    const subBase = node.firstElementChild;
                    const subExp = node.lastElementChild;
                    if (subBase && subExp) {
                        processNode(subBase);
                        latex += '_{';
                        processNode(subExp);
                        latex += '}';
                    }
                    break;
                case 'frac':
                    const num = node.firstElementChild;
                    const denom = node.lastElementChild;
                    if (num && denom) {
                        latex += '\\frac{';
                        processNode(num);
                        latex += '}{';
                        processNode(denom);
                        latex += '}';
                    }
                    break;
                case 'int':
                    const lowLimit = node.querySelector('msub > mn, msub > mi');
                    const upLimit = node.querySelector('msup > mn, msup > mi');
                    latex += '\\int';
                    if (lowLimit) latex += '_{' + lowLimit.textContent + '}';
                    if (upLimit) latex += '^{' + upLimit.textContent + '}';
                    break;
                case 'sum':
                    latex += '\\sum';
                    break;
                case 'sqrt':
                    latex += '\\sqrt{';
                    Array.from(node.children).forEach(child => processNode(child));
                    latex += '}';
                    break;
                case 'sin':
                case 'cos':
                case 'tan':
                case 'log':
                case 'ln':
                    latex += '\\' + tag;
                    break;
                default:
                    Array.from(node.children).forEach(child => processNode(child));
                    break;
            }
        };

        Array.from(mathEl.children).forEach(child => processNode(child));
        return latex;
    } catch (e) {
        return null;
    }
}

async function sendMessage() {
    const input = document.getElementById('chatInput');
    const text = input.value.trim();
    const posFiles = positiveFiles;
    const detFiles = detectFiles;

    if (!text && posFiles.length === 0 && detFiles.length === 0) {
        return;
    }
    if (isSending) return;

    isSending = true;
    abortController = new AbortController();

    document.getElementById('stopBtn').classList.add('show');

    addUserMessage(text, posFiles.length, detFiles.length);
    input.value = '';
    clearUploadFiles();
    scrollToBottom();

    try {
        const formData = new FormData();
        formData.append('text', text);
        formData.append('session_id', currentChatId);
        formData.append('timestamp', timestamp);
        formData.append('stream', 'true');

        for (let file of posFiles) {
            formData.append('positiveSampleFile', file);
        }
        for (let file of detFiles) {
            formData.append('detectSampleFile', file);
        }

        await handleStreamResponse(formData);

    } catch (e) {
        if (e.name !== 'AbortError') {
            addAiMessage(`❌ 网络错误：${e.message}`);
        }
    } finally {
        isSending = false;
        abortController = null;
        document.getElementById('stopBtn').classList.remove('show');
        scrollToBottom();
    }
}

function stopGeneration() {
    if (abortController) {
        abortController.abort();
        document.getElementById('stopBtn').classList.remove('show');
    }
}

async function handleStreamResponse(formData) {
    const msgId = 'ai-' + Date.now();
    const container = document.getElementById('chatMessages');
    const div = document.createElement('div');
    div.id = msgId;
    div.className = 'message ai';

    let uploadedImagesHtml = '';
    const detectFiles = formData.getAll('detectSampleFile');
    const positiveFiles = formData.getAll('positiveSampleFile');
    
    if (detectFiles.length > 0 || positiveFiles.length > 0) {
        uploadedImagesHtml = '<div class="uploaded-images" style="margin-bottom: 15px;">';
        
        detectFiles.forEach((file, index) => {
            const url = URL.createObjectURL(file);
            const fileType = file.type.split('/')[0];
            if (fileType === 'video') {
                uploadedImagesHtml += `<div class="uploaded-image-item" style="display: inline-block; margin-right: 10px; margin-bottom: 10px;">
                    <video src="${url}" controls style="max-width: 200px; max-height: 150px; border: 1px solid #ddd; border-radius: 4px;" />
                    <div style="text-align: center; font-size: 12px; color: #666; margin-top: 4px;">待检测 #${index + 1}</div>
                </div>`;
            } else {
                uploadedImagesHtml += `<div class="uploaded-image-item" style="display: inline-block; margin-right: 10px; margin-bottom: 10px;">
                    <img src="${url}" alt="${file.name}" class="clickable-image" onclick="openLightbox('${url}')" style="max-width: 200px; max-height: 150px; border: 1px solid #ddd; border-radius: 4px;" />
                    <div style="text-align: center; font-size: 12px; color: #666; margin-top: 4px;">待检测 #${index + 1}</div>
                </div>`;
            }
        });
        
        positiveFiles.forEach((file, index) => {
            const url = URL.createObjectURL(file);
            const fileType = file.type.split('/')[0];
            if (fileType === 'video') {
                uploadedImagesHtml += `<div class="uploaded-image-item" style="display: inline-block; margin-right: 10px; margin-bottom: 10px;">
                    <video src="${url}" controls style="max-width: 200px; max-height: 150px; border: 1px solid #ddd; border-radius: 4px;" />
                    <div style="text-align: center; font-size: 12px; color: #666; margin-top: 4px;">正样本 #${index + 1}</div>
                </div>`;
            } else {
                uploadedImagesHtml += `<div class="uploaded-image-item" style="display: inline-block; margin-right: 10px; margin-bottom: 10px;">
                    <img src="${url}" alt="${file.name}" class="clickable-image" onclick="openLightbox('${url}')" style="max-width: 200px; max-height: 150px; border: 1px solid #ddd; border-radius: 4px;" />
                    <div style="text-align: center; font-size: 12px; color: #666; margin-top: 4px;">正样本 #${index + 1}</div>
                </div>`;
            }
        });
        
        uploadedImagesHtml += '</div>';
    }

    div.innerHTML = `
        <div class="avatar">Zero</div>
        <div class="bubble">
            ${uploadedImagesHtml}
            <div class="thinking-section" style="display:none;">
                <div class="thinking-header" onclick="toggleThinking(this)">
                    <span class="thinking-title">Zero处理过程</span>
                    <span class="collapse-icon">▼</span>
                </div>
                <div class="thinking-content"></div>
            </div>
            <div class="response-content markdown-body"><span class="typing-cursor"></span></div>
        </div>
    `;
    container.appendChild(div);
    scrollToBottom();

    const bubble = div.querySelector('.bubble');
    const thinkingSection = div.querySelector('.thinking-section');
    const thinkingContent = div.querySelector('.thinking-content');
    const responseContent = div.querySelector('.response-content');

    let fullText = '';
    let thinkingText = '';
    const decoder = new TextDecoder('utf-8');
    let consumedTokens = 0;
    let hasToolCall = false;

    try {
        const res = await fetch('/api/chat', {
            method: 'POST',
            body: formData,
            signal: abortController ? abortController.signal : undefined
        });

        if (!res.ok) {
            responseContent.innerHTML = '❌ 请求失败';
            return;
        }

        const reader = res.body.getReader();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });

            while (buffer.length > 0) {
                const statusMatch = buffer.match(/^\[STATUS\]([\s\S]*?)\[\/STATUS\]/);
                const thinkingMatch = buffer.match(/^\[THINKING\]([\s\S]*?)\[\/THINKING\]/);
                const toolCallMatch = buffer.match(/^\[TOOL_CALL\]([\s\S]*?)\[\/TOOL_CALL\]/);
                const observationMatch = buffer.match(/^\[OBSERVATION\]([\s\S]*?)\[\/OBSERVATION\]/);
                const errorMatch = buffer.match(/^\[ERROR\]([\s\S]*?)\[\/ERROR\]/);
                const metadataMatch = buffer.match(/^\[ZERO_METADATA\]([\s\S]*?)\[\/ZERO_METADATA\]/);
                const midMetadataIndex = buffer.indexOf('[ZERO_METADATA]');
                
                if (statusMatch) {
                    thinkingText += `<div class="status-item">${statusMatch[1]}</div>`;
                    thinkingSection.style.display = 'block';
                    thinkingContent.innerHTML = thinkingText;
                    buffer = buffer.substring(statusMatch[0].length);
                } else if (thinkingMatch) {
                    thinkingText += `<div class="thinking-item">${renderMarkdown(thinkingMatch[1])}</div>`;
                    thinkingSection.style.display = 'block';
                    thinkingContent.innerHTML = thinkingText;
                    buffer = buffer.substring(thinkingMatch[0].length);
                } else if (toolCallMatch) {
                    if (!hasToolCall && fullText.trim()) {
                        let cleanText = fullText.replace(/<tool_call>[\s\S]*?<\/tool_call>/g, '').trim();
                        if (cleanText) {
                            thinkingText += `<div class="thinking-item">${renderMarkdown(cleanText)}</div>`;
                        }
                        fullText = '';
                        responseContent.innerHTML = '<span class="typing-cursor"></span>';
                    }
                    hasToolCall = true;
                    try {
                        const toolCalls = JSON.parse(toolCallMatch[1]);
                        const toolHtml = toolCalls.map(tc => 
                            `<div class="tool-call-item">
                                <div class="tool-name">${tc.name}</div>
                                <pre class="tool-args">${JSON.stringify(tc.arguments, null, 2)}</pre>
                            </div>`
                        ).join('');
                        thinkingText += toolHtml;
                    } catch (e) {
                        thinkingText += `<div class="tool-call-item"><pre>${toolCallMatch[1]}</pre></div>`;
                    }
                    thinkingSection.style.display = 'block';
                    thinkingContent.innerHTML = thinkingText;
                    buffer = buffer.substring(toolCallMatch[0].length);
                } else if (observationMatch) {
                    let observationHtml = `<div class="observation-item">
                        <div class="observation-label">观察结果</div>`;
                    try {
                        const observationData = JSON.parse(observationMatch[1]);
                        if (observationData.success && observationData.results && Array.isArray(observationData.results)) {
                            observationData.results.forEach((result, index) => {
                                const fileName = result.file_name || result.filename || '';
                                const status = result.status || '';
                                const confidence = result.confidence || 0;
                                const description = result.description || '';
                                
                                let imageHtml = '';
                                if (fileName) {
                                    const imageUrl = `/uploads/${currentChatId}/aim_detect/${fileName}`;
                                    imageHtml = `<div class="result-image-wrapper" style="margin-bottom: 10px;">
                                        <img src="${imageUrl}" alt="${fileName}" class="result-image" style="max-width: 300px; max-height: 200px; border: 1px solid #ddd; border-radius: 4px;" />
                                        <div class="result-image-caption">${fileName}</div>
                                    </div>`;
                                }
                                
                                observationHtml += `<div class="detection-result" style="margin-bottom: 15px; padding: 10px; border: 1px solid #eee; border-radius: 6px;">
                                    ${imageHtml}
                                    <div class="result-info">
                                        <span class="result-status ${status === '异常' ? 'status-abnormal' : status === '正常' ? 'status-normal' : 'status-error'}">${status}</span>
                                        <span class="result-confidence">置信度: ${confidence.toFixed(4)}</span>
                                        ${description ? `<div class="result-description" style="margin-top: 5px; color: #666; font-size: 14px;">${description}</div>` : ''}
                                    </div>
                                </div>`;
                            });
                        } else if (observationData.success && observationData.image_base64) {
                            observationHtml += `<div class="crop-result" style="margin-bottom: 15px; padding: 10px; border: 1px solid #eee; border-radius: 6px;">
                                <div style="margin-bottom: 10px;">
                                    <img src="data:image/jpeg;base64,${observationData.image_base64}" alt="裁剪放大结果" style="max-width: 400px; max-height: 300px; border: 1px solid #ddd; border-radius: 4px;" />
                                </div>
                                <div style="font-size: 14px; color: #666;">
                                    ${observationData.cropped_size ? `<div>裁剪区域: ${observationData.cropped_size.width} × ${observationData.cropped_size.height}</div>` : ''}
                                    ${observationData.zoomed_size ? `<div>放大后: ${observationData.zoomed_size.width} × ${observationData.zoomed_size.height}</div>` : ''}
                                    ${observationData.zoom_factor ? `<div>放大倍数: ${observationData.zoom_factor}x</div>` : ''}
                                </div>
                            </div>`;
                        } else {
                            observationHtml += `<pre style="white-space: pre-wrap; max-height: 300px; overflow-y: auto;">${JSON.stringify(observationData, null, 2)}</pre>`;
                        }
                    } catch (e) {
                        observationHtml += `<pre style="white-space: pre-wrap; max-height: 300px; overflow-y: auto;">${observationMatch[1]}</pre>`;
                    }
                    observationHtml += `</div>`;
                    thinkingText += observationHtml;
                    thinkingSection.style.display = 'block';
                    thinkingContent.innerHTML = thinkingText;
                    buffer = buffer.substring(observationMatch[0].length);
                } else if (errorMatch) {
                    responseContent.innerHTML = `❌ ${errorMatch[1]}`;
                    buffer = buffer.substring(errorMatch[0].length);
                } else if (metadataMatch) {
                    try {
                        const metadata = JSON.parse(metadataMatch[1]);
                        const tokenUsage = metadata.token_usage || {};
                        consumedTokens = tokenUsage.single || tokenUsage.current || 0;
                        const currentTokens = tokenUsage.current || 0;
                        const maxTokens = tokenUsage.max || MAX_MODEL_LEN;
                        updateTokenProgress(currentTokens, maxTokens);
                    } catch (e) { }
                    buffer = buffer.substring(metadataMatch[0].length);
                } else {
                    const tagIndex = buffer.search(/\[(TOOL_CALL|OBSERVATION|STATUS|THINKING|ERROR|ZERO_METADATA)\]/);
                    if (tagIndex > 0) {
                        fullText += buffer.substring(0, tagIndex);
                        buffer = buffer.substring(tagIndex);
                    } else if (midMetadataIndex > 0) {
                        fullText += buffer.substring(0, midMetadataIndex);
                        buffer = buffer.substring(midMetadataIndex);
                    } else {
                        fullText += buffer;
                        buffer = '';
                    }
                    responseContent.innerHTML = renderMarkdown(fullText) + '<span class="typing-cursor"></span>';
                }

                scrollToBottom();
            }
        }

        fullText = fullText.trim();
        responseContent.innerHTML = renderMarkdown(fullText);

        if (thinkingText) {
            thinkingSection.style.display = 'block';
            toggleThinking(thinkingSection.querySelector('.thinking-header'));
        }

        if (consumedTokens > 0) {
            bubble.innerHTML += `<div class="feedback-buttons">
                <span class="token-consumed">消耗token：${consumedTokens}</span>
                <button class="feedback-btn accurate" onclick="submitFeedback('${msgId}', 'accurate')" title="准确">👍</button>
                <button class="feedback-btn inaccurate" onclick="submitFeedback('${msgId}', 'inaccurate')" title="有误">👎</button>
            </div>`;
        }

    } catch (e) {
        if (e.name !== 'AbortError') {
            responseContent.innerHTML = '❌ 生成中断';
        } else {
            responseContent.innerHTML = renderMarkdown(fullText);
        }
    }

    scrollToBottom();
}

function toggleThinking(header) {
    const thinkingSection = header.parentElement;
    const thinkingContent = thinkingSection.querySelector('.thinking-content');
    const icon = header.querySelector('.collapse-icon');
    const isHidden = thinkingContent.style.display === 'none';

    if (isHidden) {
        thinkingContent.style.display = 'block';
        icon.textContent = '▼';
    } else {
        thinkingContent.style.display = 'none';
        icon.textContent = '▲';
    }
}

function submitFeedback(msgId, feedbackType) {
    const btn = event.target;
    btn.disabled = true;
    btn.classList.add('active');
    btn.style.backgroundColor = feedbackType === 'accurate' ? 'var(--success)' : 'var(--danger)';
    btn.style.color = '#fff';
    btn.style.borderColor = feedbackType === 'accurate' ? 'var(--success)' : 'var(--danger)';

    fetch('/api/chat/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            msg_id: msgId,
            feedback: feedbackType,
            session_id: currentChatId
        })
    }).catch(() => { });
}

async function compressMemory() {
    const btn = document.getElementById('compressBtn');
    btn.disabled = true;
    btn.textContent = '压缩中...';

    try {
        const res = await fetch('/api/chat/compress', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: currentChatId })
        });

        const data = await res.json();
        if (data.success) {
            updateTokenProgress(data.data?.token_count || 0);
        }
    } catch (e) {
        console.error('压缩失败:', e);
    } finally {
        btn.disabled = false;
        btn.textContent = '压缩记忆';
    }
}

function addUserMessage(text, posCount, detCount) {
    const container = document.getElementById('chatMessages');
    const div = document.createElement('div');
    div.className = 'message user';

    let fileInfo = '';
    if (posCount > 0 || detCount > 0) {
        fileInfo = `<div class="file-preview">📎 正样本 ${posCount} 个 | 待检测样本 ${detCount} 个</div>`;
    }

    div.innerHTML = `
        <div class="avatar"></div>
        <div class="bubble">
            ${text.replace(/\n/g, '<br>')}
            ${fileInfo}
        </div>
    `;
    container.appendChild(div);
}

function addAiMessage(markdownText) {
    const container = document.getElementById('chatMessages');
    const div = document.createElement('div');
    div.className = 'message ai';
    div.innerHTML = `
        <div class="avatar">Zero</div>
        <div class="bubble markdown-body">${renderMarkdown(markdownText)}</div>
    `;
    container.appendChild(div);
}

function scrollToBottom() {
    const container = document.getElementById('chatContainer');
    setTimeout(() => {
        container.scrollTop = container.scrollHeight;
    }, 20);
}

async function loadConversations(keyword = '') {
    try {
        const url = keyword ? `/api/chat/conversations?keyword=${encodeURIComponent(keyword)}` : '/api/chat/conversations';
        const res = await fetch(url);
        const data = await res.json();
        const chatList = document.getElementById('chatList');
        chatList.innerHTML = '';

        if (data.success && data.data && data.data.length > 0) {
            data.data.forEach(conv => {
                const item = document.createElement('div');
                item.className = 'chat-item';
                item.dataset.chatId = conv.id;
                item.dataset.title = conv.title;
                item.onclick = function () { selectChat(this); };
                item.innerHTML = `
                    <div class="chat-info">
                        <div class="chat-name" onclick="editChatName(event, this)">${conv.title || '未命名对话'}</div>
                        <div class="chat-preview">${conv.message_count} 条消息</div>
                    </div>
                    <span class="delete-chat" onclick="deleteChat(event)">✕</span>
                `;
                chatList.appendChild(item);
            });

            await selectLastConversation();
        } else {
            await createNewChat();
        }
    } catch (e) {
        console.error('加载会话列表失败:', e);
        await createNewChat();
    }
}

async function createNewChat(title = null) {
    try {
        const options = {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        };
        if (title) {
            options.body = JSON.stringify({ title });
        }
        const res = await fetch('/api/chat/conversations', options);
        const data = await res.json();

        if (data.success && data.data) {
            const chatList = document.getElementById('chatList');
            const item = document.createElement('div');
            item.className = 'chat-item';
            item.dataset.chatId = data.data.id;
            item.dataset.title = data.data.title;
            item.onclick = function () { selectChat(this); };
            item.innerHTML = `
                <div class="chat-info">
                    <div class="chat-name" onclick="editChatName(event, this)">${data.data.title}</div>
                    <div class="chat-preview">开始新的对话...</div>
                </div>
                <span class="delete-chat" onclick="deleteChat(event)">✕</span>
            `;

            chatList.insertBefore(item, chatList.firstChild);
            selectChat(item);
        } else {
            alert(data.message || '创建对话失败');
        }
    } catch (e) {
        console.error('创建对话失败:', e);
    }
}

async function selectLastConversation() {
    try {
        const res = await fetch('/api/chat/last-conversation');
        const data = await res.json();

        if (data.success && data.data && data.data.session_id) {
            const item = document.querySelector(`.chat-item[data-chat-id="${data.data.session_id}"]`);
            if (item) {
                selectChat(item);
                return;
            }
        }
    } catch (e) {
        console.error('获取上次会话失败:', e);
    }

    const firstItem = document.querySelector('.chat-item');
    if (firstItem) {
        selectChat(firstItem);
    }
}

async function selectChat(item) {
    if (!item) return;

    document.querySelectorAll('.chat-item').forEach(el => el.classList.remove('active'));
    item.classList.add('active');

    currentChatId = item.dataset.chatId;
    const chatNameEl = item.querySelector('.chat-name');
    const title = chatNameEl ? chatNameEl.textContent : '未命名对话';
    document.getElementById('headerTitle').textContent = title;

    updateTokenProgress(0);
    document.getElementById('chatInput').value = '';
    document.getElementById('stopBtn').classList.remove('show');
    document.getElementById('positiveFile').value = '';
    document.getElementById('detectFile').value = '';
    positiveCount = 0;
    detectCount = 0;
    updateUploadHint();
    isSending = false;

    await fetch(`/api/chat/conversations/open`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title })
    }).catch(() => { });

    await loadConversationHistory(currentChatId, 6);

    scrollToBottom();
}

let isLoadingHistory = false;
let totalMessageCount = 0;
let loadedMessageCount = 0;
const HISTORY_PAGE_SIZE = 6;

async function loadConversationHistory(session_id, limit = 3, append = false) {
    const chatContainer = document.getElementById('chatContainer');
    const chatMessages = document.getElementById('chatMessages');

    try {
        isLoadingHistory = true;
        const offset = append ? loadedMessageCount : 0;
        const res = await fetch(`/api/chat/conversations/${session_id}?limit=${limit}&offset=${offset}`);
        const data = await res.json();

        if (data.success && data.data) {
            totalMessageCount = data.data.total_messages || data.data.messages?.length || 0;

            if (data.data.messages && data.data.messages.length > 0) {
                if (append && chatMessages) {
                    const currentScrollTop = chatContainer.scrollTop;
                    const currentScrollHeight = chatContainer.scrollHeight;

                    let html = '';
                    data.data.messages.forEach(msg => {
                        html += renderMessage(msg);
                    });
                    chatMessages.insertAdjacentHTML('afterbegin', html);

                    loadedMessageCount += data.data.messages.length;

                    setTimeout(() => {
                        chatContainer.scrollTop = chatContainer.scrollHeight - currentScrollHeight + currentScrollTop;
                    }, 50);
                } else {
                    let html = '<div class="chat-messages" id="chatMessages">';

                    data.data.messages.forEach(msg => {
                        html += renderMessage(msg);
                    });
                    html += '</div>';
                    chatContainer.innerHTML = html;

                    loadedMessageCount = data.data.messages.length;
                    setupScrollListener();
                }
            } else if (!append) {
                chatContainer.innerHTML = `
                    <div class="chat-messages" id="chatMessages">
                        <div class="message ai">
                            <div class="avatar">Zero</div>
                            <div class="bubble markdown-body">
                                你好！我是零样本故障检测智能体Zero ✨<br>
                                点击左下角的<strong>+</strong>按钮上传待检测样本和正样本，然后描述要检测的故障形态，我会为你完成检测分析。
                            </div>
                        </div>
                    </div>
                `;
                loadedMessageCount = 0;
            }
        } else if (!append) {
            chatContainer.innerHTML = `
                <div class="chat-messages" id="chatMessages">
                    <div class="message ai">
                        <div class="avatar">Zero</div>
                        <div class="bubble markdown-body">
                            你好！我是零样本故障检测智能体Zero ✨<br>
                            点击左下角的<strong>+</strong>按钮上传待检测样本和正样本，然后描述要检测的故障形态，我会为你完成检测分析。
                        </div>
                    </div>
                </div>
            `;
            loadedMessageCount = 0;
        }
    } catch (e) {
        console.error('加载历史记录失败:', e);
        if (!append) {
            chatContainer.innerHTML = `
                <div class="chat-messages" id="chatMessages">
                    <div class="message ai">
                        <div class="avatar">Zero</div>
                        <div class="bubble markdown-body">
                            你好！我是零样本故障检测智能体Zero ✨<br>
                            点击左下角的<strong>+</strong>按钮上传待检测样本和正样本，然后描述要检测的故障形态，我会为你完成检测分析。
                        </div>
                    </div>
                </div>
            `;
            loadedMessageCount = 0;
        }
    } finally {
        isLoadingHistory = false;
    }
}

function setupScrollListener() {
    const chatContainer = document.getElementById('chatContainer');
    if (!chatContainer) return;

    chatContainer.removeEventListener('scroll', handleScroll);
    chatContainer.addEventListener('scroll', handleScroll);
}

function handleScroll(e) {
    const chatContainer = e.target;
    const scrollTop = chatContainer.scrollTop;

    if (scrollTop < 60 && !isLoadingHistory) {
        if (loadedMessageCount < totalMessageCount) {
            loadConversationHistory(currentChatId, HISTORY_PAGE_SIZE, true);
        }
    }
}

function renderMessage(msg) {
    if (msg.role === 'user') {
        return `
            <div class="message user">
                <div class="avatar"></div>
                <div class="bubble">${msg.content.replace(/\n/g, '<br>')}</div>
            </div>
        `;
    } else {
        return `
            <div class="message ai">
                <div class="avatar">Zero</div>
                <div class="bubble markdown-body">${renderMarkdown(msg.content)}</div>
            </div>
        `;
    }
}

async function deleteChat(e) {
    e.stopPropagation();
    const item = e.target.closest('.chat-item');
    if (!item) return;

    if (!confirm('确定删除这个对话吗？删除后可在trash文件夹中找回。')) {
        return;
    }

    const session_id = item.dataset.chatId;

    try {
        const res = await fetch(`/api/chat/conversations/${session_id}`, {
            method: 'DELETE'
        });
        const data = await res.json();

        if (data.success) {
            const isActive = item.classList.contains('active');
            item.remove();

            const chatList = document.getElementById('chatList');
            const remaining = chatList.querySelector('.chat-item');
            if (remaining) {
                selectChat(remaining);
            } else {
                await createNewChat();
            }
        } else {
            alert(data.message || '删除失败');
        }
    } catch (e) {
        console.error('删除对话失败:', e);
        alert('删除失败');
    }
}

function editChatName(e, element) {
    e.stopPropagation();
    const text = element.textContent;
    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'chat-name-input';
    input.value = text;

    element.parentNode.replaceChild(input, element);
    input.focus();
    input.select();

    const finishEdit = async () => {
        const newText = input.value.trim();
        if (!newText) {
            element.parentNode.replaceChild(element, input);
            return;
        }

        const chatItem = input.closest('.chat-item');
        const session_id = chatItem.dataset.chatId;

        try {
            const res = await fetch(`/api/chat/conversations/${session_id}/title`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id, title: newText })
            });
            const data = await res.json();

            if (data.success) {
                const newSpan = document.createElement('div');
                newSpan.className = 'chat-name';
                newSpan.textContent = data.data.title || newText;
                newSpan.onclick = function (ev) { editChatName(ev, this); };
                input.parentNode.replaceChild(newSpan, input);

                chatItem.dataset.title = newText;

                if (chatItem.classList.contains('active')) {
                    document.getElementById('headerTitle').textContent = newText;
                }
            } else {
                alert(data.message || '更新标题失败');
                element.parentNode.replaceChild(element, input);
            }
        } catch (e) {
            console.error('更新标题失败:', e);
            element.parentNode.replaceChild(element, input);
        }
    };

    input.addEventListener('blur', finishEdit);
    input.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter') {
            ev.preventDefault();
            finishEdit();
        } else if (ev.key === 'Escape') {
            element.parentNode.replaceChild(element, input);
        }
    });
}

function editHeaderTitle(element) {
    const text = element.textContent;
    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'header-title-input';
    input.value = text;

    element.parentNode.replaceChild(input, element);
    input.focus();
    input.select();

    const finishEdit = async () => {
        const newText = input.value.trim();
        if (!newText) {
            element.parentNode.replaceChild(element, input);
            return;
        }

        try {
            const res = await fetch(`/api/chat/conversations/${currentChatId}/title`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: currentChatId, title: newText })
            });
            const data = await res.json();

            if (data.success) {
                const newDiv = document.createElement('div');
                newDiv.className = 'header-title';
                newDiv.id = 'headerTitle';
                newDiv.textContent = data.data.title || newText;
                newDiv.onclick = function () { editHeaderTitle(this); };
                input.parentNode.replaceChild(newDiv, input);

                const activeItem = document.querySelector('.chat-item.active');
                if (activeItem) {
                    const chatName = activeItem.querySelector('.chat-name');
                    chatName.textContent = data.data.title || newText;
                }
            } else {
                alert(data.message || '更新标题失败');
                element.parentNode.replaceChild(element, input);
            }
        } catch (e) {
            console.error('更新标题失败:', e);
            element.parentNode.replaceChild(element, input);
        }
    };

    input.addEventListener('blur', finishEdit);
    input.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter') {
            ev.preventDefault();
            finishEdit();
        } else if (ev.key === 'Escape') {
            element.parentNode.replaceChild(element, input);
        }
    });
}

document.getElementById('searchInput').addEventListener('input', function (e) {
    const keyword = e.target.value.trim();
    loadConversations(keyword);
});

function goBack() {
    window.location.href = "/";
}

document.getElementById('chatInput').addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

window.addEventListener('beforeunload', async function () {
    if (currentChatId) {
        try {
            await fetch('/api/chat/last-conversation', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: currentChatId })
            });
        } catch (e) {
            console.error('记录上次会话失败:', e);
        }
    }
});

async function showMemory() {
    const modal = document.getElementById('memoryModal');
    modal.classList.add('show');

    try {
        const res = await fetch('/api/chat/memory');
        const data = await res.json();

        if (data.success && data.data) {
            renderShortTermMemory('shortTermMemory', data.data.short_term || []);
            const longTerm = data.data.long_term || [];
            const structured = longTerm.filter(m => m.type === 'structured');
            const unstructured = longTerm.filter(m => m.type === 'unstructured');
            renderStructuredMemory('longTermStructured', structured);
            renderUnstructuredMemory('longTermUnstructured', unstructured);
        }
    } catch (e) {
        console.error('加载记忆失败:', e);
        document.getElementById('shortTermMemory').textContent = '加载失败';
        document.getElementById('longTermStructured').textContent = '加载失败';
        document.getElementById('longTermUnstructured').textContent = '加载失败';
    }
}

function closeMemory() {
    document.getElementById('memoryModal').classList.remove('show');
}

function switchMemoryTab(type) {
    document.querySelectorAll('.memory-tab').forEach(tab => tab.classList.remove('active'));
    document.querySelectorAll('.memory-list').forEach(list => list.style.display = 'none');
    document.getElementById('longTermSubtabs').style.display = 'none';

    if (type === 'short') {
        document.querySelectorAll('.memory-tab')[0].classList.add('active');
        document.getElementById('shortTermMemory').style.display = 'flex';
    } else {
        document.querySelectorAll('.memory-tab')[1].classList.add('active');
        document.getElementById('longTermSubtabs').style.display = 'flex';
        document.getElementById('longTermStructured').style.display = 'flex';
    }
}

function switchLongTermTab(type) {
    document.querySelectorAll('.memory-subtab').forEach(tab => tab.classList.remove('active'));
    document.getElementById('longTermStructured').style.display = 'none';
    document.getElementById('longTermUnstructured').style.display = 'none';

    if (type === 'structured') {
        document.querySelectorAll('.memory-subtab')[0].classList.add('active');
        document.getElementById('longTermStructured').style.display = 'flex';
    } else {
        document.querySelectorAll('.memory-subtab')[1].classList.add('active');
        document.getElementById('longTermUnstructured').style.display = 'flex';
    }
}

function renderShortTermMemory(containerId, memories) {
    const container = document.getElementById(containerId);

    if (!memories || memories.length === 0) {
        container.innerHTML = '<div style="color: var(--text-muted); text-align: center; padding: 20px;">暂无记忆</div>';
        return;
    }

    let html = '';
    memories.forEach(mem => {
        let filesHtml = '';
        if (mem.user_files && mem.user_files.length > 0) {
            filesHtml = '<div class="memory-files">';
            mem.user_files.forEach(filePath => {
                const fileName = filePath.split('/').pop();
                if (filePath.match(/\.(png|jpg|jpeg|gif|webp)$/i)) {
                    let fileUrl = '';
                    if (filePath.includes('/uploads/')) {
                        fileUrl = filePath.substring(filePath.indexOf('/uploads/'));
                    } else if (filePath.startsWith('uploads/')) {
                        fileUrl = '/' + filePath;
                    } else {
                        fileUrl = `/uploads/${fileName}`;
                    }
                    filesHtml += `<div class="memory-file-item" title="${fileName}">
                        <img src="${fileUrl}" class="memory-image-thumb" onerror="this.style.display='none';this.nextElementSibling.style.display='flex';">
                        <div class="memory-file-icon" style="display:none;">📷</div>
                    </div>`;
                } else {
                    filesHtml += `<div class="memory-file-item" title="${fileName}">
                        <div class="memory-file-icon">📄</div>
                    </div>`;
                }
            });
            filesHtml += '</div>';
        }

        const isSummary = mem.compressed ? '<span style="color: #667eea; font-size: 12px; margin-right: 8px;">[过往记忆总结]</span>' : '';

        html += `
            <div class="memory-item">
                ${isSummary}
                <div class="memory-user">用户: ${mem.user_message || '-'}</div>
                ${filesHtml}
                <div class="memory-response">回复: ${mem.ai_response || '-'}</div>
                <div class="memory-meta">
                    ${mem.timestamp ? '时间: ' + mem.timestamp.split('T')[0] + ' ' + mem.timestamp.split('T')[1].substring(0, 8) : ''}
                    ${mem.compressed ? ' | 已压缩' : ''}
                </div>
            </div>
        `;
    });
    container.innerHTML = html;
}

function renderStructuredMemory(containerId, memories) {
    const container = document.getElementById(containerId);

    if (!memories || memories.length === 0) {
        container.innerHTML = '<div style="color: var(--text-muted); text-align: center; padding: 20px;">暂无结构化记忆</div>';
        return;
    }

    let html = '';
    memories.forEach(mem => {
        html += `
            <div class="memory-item">
                <div style="font-weight: bold; color: var(--primary-color);">${mem.key || '未知'}</div>
                <div class="memory-response" style="margin-top: 4px;">${mem.content || '-'}</div>
                <div class="memory-meta">
                    ${mem.timestamp ? '时间: ' + mem.timestamp.split('T')[0] + ' ' + mem.timestamp.split('T')[1].substring(0, 8) : ''}
                    ${mem.priority ? ' | 优先级: ' + mem.priority : ''}
                    ${mem.tags ? ' | 标签: ' + mem.tags.join(', ') : ''}
                </div>
            </div>
        `;
    });
    container.innerHTML = html;
}

function renderUnstructuredMemory(containerId, memories) {
    const container = document.getElementById(containerId);

    if (!memories || memories.length === 0) {
        container.innerHTML = '<div style="color: var(--text-muted); text-align: center; padding: 20px;">暂无非结构化记忆</div>';
        return;
    }

    let html = '';
    memories.forEach(mem => {
        html += `
            <div class="memory-item">
                <div class="memory-response">${mem.content || '-'}</div>
                <div class="memory-meta">
                    ${mem.timestamp ? '时间: ' + mem.timestamp.split('T')[0] + ' ' + mem.timestamp.split('T')[1].substring(0, 8) : ''}
                    ${mem.priority ? ' | 优先级: ' + mem.priority : ''}
                    ${mem.tags ? ' | 标签: ' + mem.tags.join(', ') : ''}
                </div>
            </div>
        `;
    });
    container.innerHTML = html;
}

let isRecording = false;
let mediaRecorder = null;
let audioChunks = [];
let stream = null;
let isProcessing = false;

function logVoice(msg) {
    console.log(`[语音输入] ${new Date().toLocaleTimeString()} - ${msg}`);
}

function toggleVoiceRecording() {
    if (isRecording) {
        stopVoiceRecording();
    } else {
        startVoiceRecording();
    }
}

async function startVoiceRecording() {
    try {
        if (abortController) {
            logVoice('检测到智能体正在回复，终止当前回复...');
            abortController.abort();
            abortController = null;
        }
        
        logVoice('请求麦克风权限...');
        stream = await navigator.mediaDevices.getUserMedia({ 
            audio: {
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
                channelCount: 1
            } 
        });
        logVoice('麦克风权限获取成功');

        const preferredTypes = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/ogg'];
        let mimeType = '';
        for (const type of preferredTypes) {
            if (MediaRecorder.isTypeSupported(type)) {
                mimeType = type;
                break;
            }
        }
        
        logVoice(`使用音频格式: ${mimeType || '默认格式'}`);
        
        const options = mimeType ? { mimeType } : {};
        mediaRecorder = new MediaRecorder(stream, options);
        audioChunks = [];

        mediaRecorder.ondataavailable = function (e) {
            if (e.data.size > 0) {
                audioChunks.push(e.data);
                logVoice(`收到音频数据块，大小: ${e.data.size} bytes`);
            }
        };

        mediaRecorder.onerror = function (e) {
            console.error('MediaRecorder错误:', e);
            logVoice(`录音错误: ${e.error ? e.error.message : '未知错误'}`);
            isRecording = false;
            updateVoiceUI('idle');
            if (stream) {
                stream.getTracks().forEach(track => track.stop());
                stream = null;
            }
            mediaRecorder = null;
        };

        mediaRecorder.onstop = function () {
            logVoice(`录音停止，共收到 ${audioChunks.length} 个数据块`);
            const audioMimeType = mediaRecorder.mimeType || 'audio/webm';
            logVoice(`录音格式: ${audioMimeType}`);
            
            if (audioChunks.length === 0) {
                logVoice('警告: 没有收到任何音频数据块');
            }
            
            const audioBlob = new Blob(audioChunks, { type: audioMimeType });
            logVoice(`音频Blob大小: ${audioBlob.size} bytes (${(audioBlob.size / 1024).toFixed(2)} KB)`);
            
            if (audioBlob.size < 100) {
                logVoice('错误: 音频数据太小，可能录音失败');
            }
            
            if (stream) {
                stream.getTracks().forEach(track => track.stop());
                stream = null;
            }
            
            mediaRecorder = null;
            
            if (audioBlob.size > 0) {
                logVoice('调用processAudio处理音频...');
                processAudio(audioBlob, audioMimeType);
            } else {
                logVoice('音频Blob为空，跳过处理');
            }
        };

        mediaRecorder.start();
        isRecording = true;
        updateVoiceUI('recording');
        logVoice('开始录音');
    } catch (err) {
        console.error('获取麦克风权限失败:', err);
        logVoice(`麦克风权限获取失败: ${err.message}`);
        alert('无法访问麦克风，请检查浏览器权限设置');
    }
}

function stopVoiceRecording() {
    if (!isRecording) return;
    
    logVoice('用户点击结束录音');
    isRecording = false;
    
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }
    
    updateVoiceUI('idle');
}

async function processAudio(audioBlob, audioMimeType) {
    if (isProcessing) {
        logVoice('正在处理前一个音频，跳过当前');
        return;
    }
    
    isProcessing = true;
    logVoice('开始语音识别...');
    updateVoiceUI('processing');

    try {
        const ext = audioMimeType.includes('wav') ? '.wav' : 
                    audioMimeType.includes('webm') ? '.webm' : 
                    audioMimeType.includes('ogg') ? '.ogg' : '.wav';
        const filename = `recording_${Date.now()}${ext}`;
        
        logVoice(`准备发送音频文件: ${filename}, MIME类型: ${audioMimeType}`);
        
        const formData = new FormData();
        formData.append('audio', audioBlob, filename);
        formData.append('language', 'zh');
        formData.append('chat_id', currentChatId);
        logVoice(`chat_id: ${currentChatId}`);

        logVoice('发送语音识别请求到 /api/speech-to-text...');
        const res = await fetch('/api/speech-to-text', {
            method: 'POST',
            body: formData
        });

        logVoice(`HTTP响应状态码: ${res.status}`);
        
        if (!res.ok) {
            const errorText = await res.text();
            logVoice(`HTTP错误响应: ${errorText}`);
            throw new Error(`HTTP ${res.status}: ${errorText}`);
        }

        const data = await res.json();
        logVoice(`语音识别响应: 成功=${data.success}, text=${data.data?.text || '无'}`);

        if (data.success && data.data && data.data.text) {
            const text = data.data.text.trim();
            if (text) {
                logVoice(`识别成功，文本内容: "${text}"`);
                processRecognizedText(text);
            } else {
                logVoice('识别结果为空');
            }
        } else {
            logVoice(`识别失败: ${data.message || '未知错误'}`);
        }
    } catch (err) {
        console.error('语音识别请求失败:', err);
        logVoice(`语音识别请求失败: ${err.message}`);
        alert(`语音识别失败: ${err.message}`);
    } finally {
        isProcessing = false;
        updateVoiceUI('idle');
    }
}

function processRecognizedText(text) {
    const chatInput = document.getElementById('chatInput');
    chatInput.value = text;
    updateVoicePreview(text);
    
    setTimeout(() => {
        logVoice('自动发送识别的文本消息');
        sendMessage();
        clearVoicePreview();
    }, 500);
}

function updateVoicePreview(text) {
    const preview = document.getElementById('voicePreview');
    const previewText = document.getElementById('voicePreviewText');
    previewText.textContent = text;
    preview.classList.add('show');
}

function clearVoicePreview() {
    const preview = document.getElementById('voicePreview');
    const previewText = document.getElementById('voicePreviewText');
    
    preview.classList.remove('show');
    previewText.textContent = '';
    
    document.getElementById('chatInput').value = '';
}

function updateVoiceUI(state) {
    const btn = document.getElementById('voiceBtn');
    const status = document.getElementById('voiceStatus');
    const statusText = document.getElementById('voiceStatusText');
    const statusIcon = document.getElementById('voiceStatusIcon');
    const waveform = document.getElementById('voiceWaveform');

    btn.classList.remove('recording');

    switch (state) {
        case 'recording':
                btn.classList.add('recording');
                status.classList.add('show');
                statusText.textContent = '正在录音...';
                statusIcon.textContent = '🎤';
                waveform.style.display = 'flex';
                logVoice('UI状态: 录音中');
                break;
        case 'processing':
                btn.classList.add('recording');
                status.classList.add('show');
                statusText.textContent = '正在识别...';
                statusIcon.textContent = '🔍';
                waveform.style.display = 'none';
                logVoice('UI状态: 识别中');
                break;
        default:
                status.classList.remove('show');
                logVoice('UI状态: 空闲');
                break;
    }
}

function resetVoiceUI() {
    const btn = document.getElementById('voiceBtn');
    btn.classList.remove('recording');
    updateVoiceUI('idle');
}

function openLightbox(src) {
    const lightbox = document.getElementById('imageLightbox');
    const img = document.getElementById('lightboxImage');
    img.src = src;
    lightbox.classList.add('show');
}

function closeLightbox(event) {
    const lightbox = document.getElementById('imageLightbox');
    lightbox.classList.remove('show');
    if (event) {
        event.stopPropagation();
    }
}

document.addEventListener('DOMContentLoaded', function () {
    initModelInfo();
    loadConversations();
});