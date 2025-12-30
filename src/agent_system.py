import os
import re

class AIAgent:
    def __init__(self, rag_system):
        self.rag_system = rag_system
        print("🤖 AIAgent initialisé")
    
    def search_documents(self, query):
        """Recherche dans les documents"""
        try:
            context, docs = self.rag_system.query(query, k=3)
            
            if not docs:
                return f"🔍 **Recherche:** Aucun résultat pour '{query}'"
            
            # Formater joliment
            response = f"📄 **Résultats pour '{query}':**\n\n"
            
            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get("source", "Document")
                page = doc.metadata.get("page", "")
                content = doc.page_content[:400] + "..." if len(doc.page_content) > 400 else doc.page_content
                
                response += f"**{i}. {source}** (page {page})\n"
                response += f"{content}\n\n"
            
            response += f"📊 **{len(docs)} documents pertinents trouvés**"
            return response
            
        except ValueError as e:
            return f"📂 **Information:** {str(e)}\n\n➡️ Allez en mode RAG et cliquez 'Indexer les documents'"
        except Exception as e:
            return f"⚠️ **Erreur:** {str(e)}"
    
    def calculate(self, expression):
        """Calcule une expression"""
        try:
            expr = expression.strip()
            expr = expr.replace('fois', '*').replace('x', '*').replace('÷', '/')
            
            import re
            expr_clean = re.sub(r'[^\d\+\-\*\/\.\(\)\s]', '', expr)
            result = eval(expr_clean)
            
            op_symbols = {'+': '＋', '-': '－', '*': '×', '/': '÷'}
            display_expr = expression
            for old, new in op_symbols.items():
                display_expr = display_expr.replace(old, new)
                
            return f"🧮 **Calcul:** {display_expr} = **{result}**"
        except Exception as e:
            return f"❌ **Calcul impossible:** '{expression}' → Erreur: {e}"
    
    def run(self, user_input):
        """Exécute l'agent - VERSION SIMPLIFIÉE"""
        user_lower = user_input.lower().strip()
        
        # 1. CALCUL
        if any(word in user_lower for word in ['calcule', 'calcul', 'combien fait', '+', '-', '*', '/']):
            match = re.search(r'(?:calcule|calcul|combien fait)\s*(.+)', user_input, re.IGNORECASE)
            if match:
                return self.calculate(match.group(1))
            return self.calculate(user_input)
        
        # 2. SALUTATIONS
        greetings = ['bonjour', 'salut', 'hello', 'hi', 'coucou']
        if any(greet in user_lower for greet in greetings):
            return """👋 **Bonjour! Assistant IA**

**Pour utiliser:**
• Posez une question sur vos documents
• Ex: "À quelle heure sont les sauvegardes?"
• Ex: "Quelle politique de télétravail?"
• Ou faites un calcul: "Calcule 15 + 27" """
        
        # 3. TOUTES LES AUTRES QUESTIONS → RECHERCHE RAG
        return self.search_documents(user_input)