import { GoogleGenAI, Type } from '@google/genai';
import { Question, TestType } from '../types';
import { shuffle } from '../utils/shuffle';

const questionSchema = {
    type: Type.OBJECT,
    properties: {
        text: { type: Type.STRING, description: 'El texto de la pregunta.' },
        options: {
            type: Type.ARRAY,
            description: 'Una lista de opciones de respuesta.',
            items: {
                type: Type.OBJECT,
                properties: {
                    id: { type: Type.STRING, description: "Letra de la opción, e.g., 'A', 'B', 'C', 'D', 'E'." },
                    text: { type: Type.STRING, description: 'El texto de la opción.' },
                },
                required: ['id', 'text'],
            },
        },
        correctAnswerId: { type: Type.STRING, description: 'La letra ID de la respuesta correcta.' },
        explanation: { type: Type.STRING, description: 'Una explicación clara y concisa de por qué la respuesta es correcta.' },
    },
    required: ['text', 'options', 'correctAnswerId', 'explanation'],
};

const getPromptForTest = (testType: TestType, section: string, count: number): string => {
    const basePrompt = (testType === TestType.PAA)
        ? `Genera ${count} preguntas de opción múltiple para la sección "${section}" de la prueba PAA (Prueba de Aptitud Académica) de la UFM.`
        : `Genera ${count} preguntas de opción múltiple para un examen tipo OTIS, enfocado en "${section}".`;

    return `${basePrompt} Las preguntas deben ser de dificultad universitaria y variada. No repitas preguntas.`;
};

type RawQuestion = Omit<Question, 'id' | 'section'>;

export const generateQuestions = async (testType: TestType, sections: string[], questionsPerSection: { [key: string]: number }): Promise<Question[]> => {
    try {
        const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
        console.log(`Generating questions for ${testType} using Google Gemini API`);
        
        let globalId = 1;

        const promises = sections.map(async (section) => {
            const count = questionsPerSection[section];
            if (!count || count === 0) return [];

            const prompt = getPromptForTest(testType, section, count);
            console.log(`Requesting ${count} questions for section: ${section}`);

            const response = await ai.models.generateContent({
                model: 'gemini-2.5-flash',
                contents: prompt,
                config: {
                    responseMimeType: 'application/json',
                    responseSchema: {
                        type: Type.ARRAY,
                        description: `Una lista de ${count} preguntas sobre ${section}.`,
                        items: questionSchema,
                    },
                },
            });

            const text = response.text.trim();
            const sectionQuestions: RawQuestion[] = JSON.parse(text);

            if (!Array.isArray(sectionQuestions)) {
                console.error(`AI response for section ${section} was not a JSON array.`, text);
                return []; // Return empty array for this section if format is wrong
            }

            return sectionQuestions.map(q => ({ ...q, section }));
        });

        const results = await Promise.all(promises);
        const allQuestionsRaw = results.flat();
        
        const allQuestions: Question[] = allQuestionsRaw
            .filter(q => q && q.text && q.options) // Basic validation
            .map(q => ({
                ...q,
                id: globalId++,
                options: shuffle(q.options),
            }));

        if (allQuestions.length === 0) {
            throw new Error("El modelo de IA no pudo generar preguntas válidas. Inténtalo de nuevo.");
        }

        console.log(`Generated a total of ${allQuestions.length} questions.`);
        return shuffle(allQuestions);

    } catch (error) {
        console.error("Error generating questions with Google Gemini API:", error);
        const errorMessage = error instanceof Error ? error.message : String(error);
        
        if (errorMessage.toLowerCase().includes('api key')) {
            throw new Error('La clave API de Google no es válida o no está configurada. El administrador debe verificar la variable de entorno API_KEY.');
        }

        throw new Error(`Error al procesar la respuesta del modelo de IA: ${errorMessage}`);
    }
};