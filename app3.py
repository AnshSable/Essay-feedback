import streamlit as st
import re
import nltk
import os
from collections import Counter
from textstat import flesch_reading_ease, flesch_kincaid_grade
import pandas as pd
import google.generativeai as genai

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk import pos_tag

class EssayAnalyzer:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.setup_gemini()
    
    def setup_gemini(self):
        """Setup Gemini AI model"""
        try:
            # Get API key from Streamlit secrets or environment
            api_key = st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
            
            # ONLY FOR TESTING - Replace with your actual API key
            # api_key = "AIza_your_actual_api_key_here"  # UNCOMMENT AND REPLACE THIS LINE FOR TESTING
            
            if api_key:
                genai.configure(api_key=api_key)
                # Updated model name for current API version
                self.model = genai.GenerativeModel('gemini-1.5-flash')
                self.gemini_available = True
            else:
                self.gemini_available = False
        except Exception as e:
            self.gemini_available = False
            print(f"Gemini setup error: {e}")  # For debugging
    
    def generate_ai_feedback(self, essay_text):
        """Generate AI-powered feedback using Gemini"""
        if not self.gemini_available:
            return "AI feedback unavailable - API key not configured"
        
        try:
            prompt = f"""As an expert writing tutor, analyze this essay and provide detailed feedback:

Essay: "{essay_text}"

Please provide feedback in the following format:
1. STRENGTHS: What the essay does well
2. WEAKNESSES: Areas that need improvement
3. SPECIFIC SUGGESTIONS: Concrete steps to improve
4. OVERALL IMPRESSION: Brief summary of the essay's quality

Focus on:
- Argument clarity and strength
- Evidence and examples
- Writing style and flow
- Grammar and mechanics
- Organization and structure"""

            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error generating AI feedback: {str(e)}"
        
    def analyze_structure(self, text):
        """Analyze essay structure and organization"""
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        sentences = sent_tokenize(text)
        
        analysis = {
            'paragraph_count': len(paragraphs),
            'sentence_count': len(sentences),
            'avg_sentences_per_paragraph': len(sentences) / len(paragraphs) if paragraphs else 0,
            'word_count': len(word_tokenize(text)),
            'avg_words_per_sentence': len(word_tokenize(text)) / len(sentences) if sentences else 0
        }
        
        # Check for introduction and conclusion
        has_intro = len(paragraphs) > 0 and len(paragraphs[0].split()) > 30
        has_conclusion = len(paragraphs) > 1 and any(word in paragraphs[-1].lower() 
                                                   for word in ['conclusion', 'finally', 'in summary', 'to conclude'])
        
        analysis['has_clear_intro'] = has_intro
        analysis['has_clear_conclusion'] = has_conclusion
        
        return analysis
    
    def analyze_grammar_and_style(self, text):
        """Analyze grammar patterns and style issues"""
        issues = []
        suggestions = []
        
        # Check for common grammar issues
        sentences = sent_tokenize(text)
        
        # Passive voice detection
        passive_patterns = re.findall(r'\b(was|were|is|are|am|be|been|being)\s+\w+ed\b', text.lower())
        if len(passive_patterns) > len(sentences) * 0.3:
            issues.append("Overuse of passive voice")
            suggestions.append("Try using more active voice constructions")
        
        # Sentence length variation
        sentence_lengths = [len(word_tokenize(s)) for s in sentences]
        if sentence_lengths:
            length_variance = max(sentence_lengths) - min(sentence_lengths)
            if length_variance < 5:
                issues.append("Limited sentence length variation")
                suggestions.append("Vary sentence lengths for better flow")
        
        # Repetitive word usage
        words = [word.lower() for word in word_tokenize(text) 
                if word.isalpha() and word.lower() not in self.stop_words]
        word_freq = Counter(words)
        repeated_words = [word for word, count in word_freq.items() if count > len(sentences) * 0.2]
        
        if repeated_words:
            issues.append(f"Repetitive use of words: {', '.join(repeated_words[:3])}")
            suggestions.append("Use synonyms to avoid repetition")
        
        # Transition words check
        transition_words = ['however', 'therefore', 'furthermore', 'moreover', 'additionally', 
                           'consequently', 'nevertheless', 'meanwhile', 'similarly', 'conversely']
        transition_count = sum(1 for word in transition_words if word in text.lower())
        
        if transition_count < len(sentences) * 0.1:
            issues.append("Limited use of transition words")
            suggestions.append("Add more transition words to improve flow between ideas")
        
        return issues, suggestions
    
    def analyze_arguments(self, text):
        """Analyze argument strength and evidence"""
        strengths = []
        weaknesses = []
        
        # Check for evidence indicators
        evidence_words = ['study', 'research', 'data', 'statistics', 'evidence', 'example', 
                         'according to', 'studies show', 'research indicates']
        evidence_count = sum(1 for word in evidence_words if word in text.lower())
        
        if evidence_count >= 2:
            strengths.append("Uses evidence and examples to support arguments")
        else:
            weaknesses.append("Limited use of evidence or examples")
        
        # Check for counterarguments
        counter_words = ['however', 'although', 'while', 'despite', 'on the other hand', 
                        'critics argue', 'some may argue']
        counter_count = sum(1 for word in counter_words if word in text.lower())
        
        if counter_count >= 1:
            strengths.append("Acknowledges counterarguments or alternative perspectives")
        else:
            weaknesses.append("Could benefit from addressing counterarguments")
        
        # Check argument depth
        sentences = sent_tokenize(text)
        complex_sentences = [s for s in sentences if len(word_tokenize(s)) > 20]
        
        if len(complex_sentences) > len(sentences) * 0.4:
            strengths.append("Demonstrates complex reasoning and detailed analysis")
        else:
            weaknesses.append("Arguments could be more detailed and complex")
        
        return strengths, weaknesses
    
    def analyze_readability(self, text):
        """Analyze readability and clarity"""
        try:
            flesch_score = flesch_reading_ease(text)
            grade_level = flesch_kincaid_grade(text)
            
            readability_feedback = []
            
            if flesch_score > 80:
                readability_feedback.append("Very easy to read")
            elif flesch_score > 60:
                readability_feedback.append("Easy to read")
            elif flesch_score > 40:
                readability_feedback.append("Moderately difficult to read")
            else:
                readability_feedback.append("Difficult to read - consider simplifying")
            
            readability_feedback.append(f"Grade level: {grade_level:.1f}")
            
            return readability_feedback
            
        except:
            return ["Unable to calculate readability score"]
    
    def generate_comprehensive_feedback(self, text):
        """Generate comprehensive feedback for the essay"""
        if not text.strip():
            return None
        
        structure = self.analyze_structure(text)
        grammar_issues, style_suggestions = self.analyze_grammar_and_style(text)
        arg_strengths, arg_weaknesses = self.analyze_arguments(text)
        readability = self.analyze_readability(text)
        
        feedback = {
            'structure': structure,
            'strengths': [],
            'weaknesses': [],
            'suggestions': [],
            'readability': readability
        }
        
        # Structural strengths and weaknesses
        if structure['paragraph_count'] >= 3:
            feedback['strengths'].append(f"Well-organized with {structure['paragraph_count']} paragraphs")
        else:
            feedback['weaknesses'].append("Essay could benefit from better paragraph organization")
        
        if structure['has_clear_intro']:
            feedback['strengths'].append("Has a substantial introduction")
        else:
            feedback['weaknesses'].append("Introduction could be more developed")
        
        if structure['has_clear_conclusion']:
            feedback['strengths'].append("Includes a clear conclusion")
        else:
            feedback['weaknesses'].append("Needs a stronger conclusion")
        
        # Word count feedback
        if 200 <= structure['word_count'] <= 800:
            feedback['strengths'].append(f"Appropriate length ({structure['word_count']} words)")
        elif structure['word_count'] < 200:
            feedback['weaknesses'].append("Essay is quite short - consider expanding your ideas")
        else:
            feedback['weaknesses'].append("Essay is quite long - consider being more concise")
        
        # Add argument analysis
        feedback['strengths'].extend(arg_strengths)
        feedback['weaknesses'].extend(arg_weaknesses)
        
        # Add grammar and style issues
        feedback['weaknesses'].extend(grammar_issues)
        feedback['suggestions'].extend(style_suggestions)
        
        # General suggestions based on analysis
        if structure['avg_words_per_sentence'] < 10:
            feedback['suggestions'].append("Consider combining short sentences for better flow")
        elif structure['avg_words_per_sentence'] > 25:
            feedback['suggestions'].append("Break down long sentences for clarity")
        
        if structure['avg_sentences_per_paragraph'] < 3:
            feedback['suggestions'].append("Develop paragraphs with more supporting sentences")
        
        return feedback

def main():
    st.set_page_config(
        page_title="AI Essay Feedback System",
        page_icon="📝",
        layout="wide"
    )
    
    st.title("📝 AI Essay Feedback System")
    st.markdown("Get instant, comprehensive feedback on your essays with AI-powered analysis")
    
    # Initialize analyzer
    analyzer = EssayAnalyzer()
    
    # Create two columns
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.header("📄 Submit Your Essay")
        
        # Essay input
        essay_text = st.text_area(
            "Paste your essay here:",
            height=400,
            placeholder="Enter your essay text here. The system will analyze structure, arguments, grammar, and provide suggestions for improvement..."
        )
        
        # Analysis button
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            analyze_button = st.button("🔍 Analyze Essay (Rule-based)", type="primary")
        with col_btn2:
            ai_analyze_button = st.button("🤖 AI-Powered Feedback", type="secondary")
        
        if analyze_button and essay_text.strip():
            with st.spinner("Analyzing your essay..."):
                feedback = analyzer.generate_comprehensive_feedback(essay_text)
                
                if feedback:
                    # Store feedback in session state
                    st.session_state['feedback'] = feedback
                    st.session_state['ai_feedback'] = None
                    st.session_state['essay_analyzed'] = True
                    st.session_state['analysis_type'] = 'rule_based'
                    st.success("Analysis complete! Check the feedback panel.")
                else:
                    st.error("Please enter a valid essay for analysis.")
        
        elif ai_analyze_button and essay_text.strip():
            with st.spinner("Getting AI-powered feedback... This may take a moment."):
                # Get both rule-based and AI feedback
                feedback = analyzer.generate_comprehensive_feedback(essay_text)
                ai_feedback = analyzer.generate_ai_feedback(essay_text)
                
                if feedback:
                    st.session_state['feedback'] = feedback
                    st.session_state['ai_feedback'] = ai_feedback
                    st.session_state['essay_analyzed'] = True
                    st.session_state['analysis_type'] = 'ai_powered'
                    st.success("AI analysis complete! Check the feedback panel.")
                else:
                    st.error("Please enter a valid essay for analysis.")
        
        elif (analyze_button or ai_analyze_button):
            st.warning("Please enter your essay text before analyzing.")
    
    with col2:
        st.header("🎯 Feedback & Analysis")
        
        if 'essay_analyzed' in st.session_state and st.session_state['essay_analyzed']:
            feedback = st.session_state['feedback']
            analysis_type = st.session_state.get('analysis_type', 'rule_based')
            
            # Show analysis type
            if analysis_type == 'ai_powered':
                st.info("🤖 AI-Powered Analysis + Rule-Based Metrics")
            else:
                st.info("📊 Rule-Based Analysis")
            
            # Display AI feedback first if available
            if 'ai_feedback' in st.session_state and st.session_state['ai_feedback']:
                st.subheader("🤖 AI-Generated Feedback")
                
                # Check if Gemini is available
                if analyzer.gemini_available:
                    ai_feedback = st.session_state['ai_feedback']
                    if "Error" not in ai_feedback and "unavailable" not in ai_feedback:
                        st.markdown(ai_feedback)
                    else:
                        st.error(ai_feedback)
                        st.info("Falling back to rule-based analysis below.")
                else:
                    st.warning("🔑 **Gemini AI not configured.** Add your API key to get AI-powered feedback!")
                    st.markdown("""
                    **To enable AI feedback:**
                    1. Get a free API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
                    2. Add it to Streamlit secrets or environment variables as `GEMINI_API_KEY`
                    """)
                
                st.divider()
            
            # Display essay statistics
            st.subheader("📊 Essay Statistics")
            stats_col1, stats_col2 = st.columns(2)
            
            with stats_col1:
                st.metric("Word Count", feedback['structure']['word_count'])
                st.metric("Paragraphs", feedback['structure']['paragraph_count'])
            
            with stats_col2:
                st.metric("Sentences", feedback['structure']['sentence_count'])
                st.metric("Avg Words/Sentence", f"{feedback['structure']['avg_words_per_sentence']:.1f}")
            
            # Readability
            st.subheader("📖 Readability")
            for item in feedback['readability']:
                st.info(item)
            
            # Strengths
            st.subheader("✅ Strengths")
            if feedback['strengths']:
                for strength in feedback['strengths']:
                    st.success(f"• {strength}")
            else:
                st.info("Keep working to develop the strengths of your essay!")
            
            # Weaknesses
            st.subheader("⚠️ Areas for Improvement")
            if feedback['weaknesses']:
                for weakness in feedback['weaknesses']:
                    st.warning(f"• {weakness}")
            else:
                st.success("Great job! No major weaknesses identified.")
            
            # Suggestions
            st.subheader("💡 Suggestions")
            if feedback['suggestions']:
                for suggestion in feedback['suggestions']:
                    st.info(f"• {suggestion}")
            else:
                st.success("Your essay is well-written! Keep up the good work.")
            
            # Overall grade estimation
            st.subheader("📈 Overall Assessment")
            
            strength_score = len(feedback['strengths']) * 2
            weakness_penalty = len(feedback['weaknesses']) * 1
            structure_bonus = 2 if feedback['structure']['has_clear_intro'] and feedback['structure']['has_clear_conclusion'] else 0
            
            total_score = max(0, min(10, 6 + strength_score - weakness_penalty + structure_bonus))
            
            if total_score >= 8:
                st.success(f"**Estimated Score: {total_score}/10** - Excellent work!")
            elif total_score >= 6:
                st.info(f"**Estimated Score: {total_score}/10** - Good work with room for improvement")
            else:
                st.warning(f"**Estimated Score: {total_score}/10** - Needs significant improvement")
            
        else:
            st.info("👆 Submit your essay in the left panel to get detailed feedback!")
            
            # # Show example
            # st.subheader("📋 What You'll Get:")
            # st.markdown("""
            # **Comprehensive Analysis Including:**
            # - **Structure Analysis**: Paragraph organization, introduction/conclusion
            # - **Argument Evaluation**: Evidence usage, counterarguments, reasoning depth
            # - **Grammar & Style**: Common issues, sentence variety, word choice
            # - **Readability Score**: Grade level and accessibility assessment
            # - **Actionable Suggestions**: Specific improvements you can make
            # - **Overall Assessment**: Estimated score with detailed breakdown
            # """)
    
    # Additional features in sidebar
    # st.sidebar.header("🛠️ Features")
    # st.sidebar.markdown("""
    # **This AI Feedback System Analyzes:**
    # - Essay structure and organization
    # - Argument strength and evidence
    # - Grammar and style patterns
    # - Readability and clarity
    # - Transition usage
    # - Sentence variety
    # - Word choice and repetition
    
    # **Perfect for:**
    # - Students seeking peer feedback
    # - Writers improving their craft
    # - Teachers supplementing grading
    # - Self-assessment and revision
    # """)
    
    # st.sidebar.header("📚 Tips for Better Essays")
    # st.sidebar.markdown("""
    # 1. **Strong Introduction**: Hook readers and present your thesis clearly
    # 2. **Evidence-Based Arguments**: Support claims with examples, data, or research
    # 3. **Logical Flow**: Use transitions between paragraphs and ideas
    # 4. **Varied Sentences**: Mix short and long sentences for rhythm
    # 5. **Clear Conclusion**: Summarize key points and reinforce your thesis
    # """)
    
    # Sample essay for testing
#     if st.sidebar.button("📖 Load Sample Essay"):
#         sample_essay = """The Impact of Social Media on Modern Communication

# Social media has fundamentally transformed how we communicate in the 21st century. Platforms like Facebook, Twitter, and Instagram have created unprecedented opportunities for global connection, but they have also introduced new challenges to meaningful human interaction.

# One of the most significant benefits of social media is its ability to connect people across vast distances. Research indicates that 72% of adults use at least one social media platform, enabling families separated by geography to maintain close relationships. Furthermore, social media has democratized information sharing, allowing individuals to access news and perspectives from around the world instantly.

# However, critics argue that social media has led to a decline in the quality of communication. Studies show that face-to-face conversations have decreased by 25% among teenagers since 2010. The brevity required by platforms like Twitter has also contributed to oversimplification of complex issues, reducing nuanced discussions to hashtags and soundbites.

# Despite these concerns, social media continues to evolve as a communication tool. The key lies in finding balance – using these platforms to enhance rather than replace traditional forms of human connection. As we move forward, digital literacy education becomes crucial to help users navigate this new communication landscape effectively.

# In conclusion, while social media presents both opportunities and challenges for modern communication, its impact is undeniably significant. By understanding both its benefits and limitations, we can harness its power while preserving the depth and authenticity of human connection."""
        
#         st.session_state['sample_essay'] = sample_essay
#         st.rerun()
    
#     # Load sample essay if requested
#     if 'sample_essay' in st.session_state:
#         essay_text = st.session_state['sample_essay']
#         del st.session_state['sample_essay']  # Clear after loading
#         st.rerun()

if __name__ == "__main__":
    main()